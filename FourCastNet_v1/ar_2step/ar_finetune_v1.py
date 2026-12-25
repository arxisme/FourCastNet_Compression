"""
ar_finetune_v1.py
=================
2-Step Autoregressive (AR-2Step) fine-tuning & 7-day rollout evaluation for
FourCastNet v1 (AFNONet, 20 channels, 720x1440) using the existing 5-year CRA5
archive on the IITG cluster.

Supports:
  - `--predecode-only`: Pre-decodes CRA5 .bin files into normalized 20-ch FP16 cache in $TMPDIR.
  - `--mode kd` / `--mode ft`: Runs 2-step AR recovery (default 5 epochs, lr=1e-5, cosine LR).
  - `--eval-only`: Evaluates 7-day (28-step) 2018 rollouts (RMSE & ACC for z500, t850, t2m, u10, v10).
"""

import argparse
import glob
import os
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from networks.afnonet import AFNONet


# Canonical 20-channel ordering of FourCastNet v1 (AFNO)
FCNV1_20_CHANNELS = [
    "u10", "v10", "t2m", "sp", "msl",
    "t850", "u1000", "v1000", "z1000",
    "u850", "v850", "z850",
    "u500", "v500", "z500", "t500",
    "z50", "r500", "r850", "tcwv",
]
PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
ERA5_37_LEVELS = [
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300,
    350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900,
    925, 950, 975, 1000,
]
EVAL_VARS = ["z500", "t850", "t2m", "u10", "v10"]
EVAL_IDX = {v: FCNV1_20_CHANNELS.index(v) for v in EVAL_VARS}

CRA5_ALIASES = {
    "u10": ["u10", "u10m", "10m_u_component_of_wind"],
    "v10": ["v10", "v10m", "10m_v_component_of_wind"],
    "t2m": ["t2m", "2m_temperature"],
    "sp": ["sp", "surface_pressure"],
    "msl": ["msl", "mean_sea_level_pressure"],
    "tcwv": ["tcwv", "total_column_water_vapour", "total_column_water_vapor"],
}


def get_lat_weights(nlat=720, device="cpu", dtype=torch.float32):
    lats = torch.linspace(90.0, -90.0, nlat, device=device, dtype=torch.float32)
    w = torch.cos(torch.deg2rad(lats))
    w = w / w.mean()
    return w.view(1, 1, nlat, 1).to(dtype)


def lat_mse(pred, target):
    w = get_lat_weights(pred.shape[-2], device=pred.device, dtype=pred.dtype)
    return (((pred - target) ** 2) * w).mean()


def compute_tcwv(q_levels, sp_pa=None, levels_hpa=PRESSURE_LEVELS):
    """Hydrostatic TCWV = (1/g) * integral_0^{sp} max(q, 0) dp, masked above surface pressure sp."""
    g = 9.80665
    q_pos = torch.clamp(q_levels, min=0.0)
    p_pa = torch.tensor(levels_hpa, dtype=q_levels.dtype, device=q_levels.device).view(-1, 1, 1) * 100.0
    if sp_pa is not None:
        p_eff = torch.minimum(p_pa, sp_pa.unsqueeze(0))
        dp = torch.clamp(p_eff[1:] - p_eff[:-1], min=0.0)
        q_mid = 0.5 * (q_pos[:-1] + q_pos[1:])
        return (q_pos[0] * p_eff[0] + torch.sum(q_mid * dp, dim=0)) / g
    dp = (p_pa[1:] - p_pa[:-1])
    q_mid = 0.5 * (q_pos[:-1] + q_pos[1:])
    return torch.sum(q_mid * dp, dim=0) / g


def load_v1_stats(stats_dir):
    m = np.load(os.path.join(stats_dir, "global_means.npy"))
    s = np.load(os.path.join(stats_dir, "global_stds.npy"))
    m = (m[0, :20] if m.ndim >= 2 else m[:20]).reshape(20, 1, 1).astype(np.float32)
    s = (s[0, :20] if s.ndim >= 2 else s[:20]).reshape(20, 1, 1).astype(np.float32)
    return m, s


class CRA5To20ChAdapter:
    def __init__(self, device="cuda"):
        from cra5.api import cra5_api

        self.device = device if torch.cuda.is_available() else "cpu"
        self.api = cra5_api(device=self.device)
        self.vmap = {k.lower(): v for k, v in getattr(self.api, "vname_to_channels", {}).items()}
        self.ch_idx = {}
        for ch in FCNV1_20_CHANNELS:
            cand = f"{ch[0]}_{ch[1:]}" if (len(ch) > 1 and ch[0] in "uvztrq" and ch[1:].isdigit()) else ch
            cands = CRA5_ALIASES.get(ch, [cand, ch])
            self.ch_idx[ch] = next((self.vmap[c.lower()] for c in cands if c.lower() in self.vmap), None)

    @torch.no_grad()
    def decode_to_20ch(self, bin_path):
        dec = self.api.decode_from_bin(custom_path=bin_path, return_format="de_normalized")
        rec = dec["x_hat"] if isinstance(dec, dict) else dec
        if not torch.is_tensor(rec):
            rec = torch.from_numpy(rec)
        rec = rec.squeeze(0).float()[..., :720, :1440]
        out = torch.zeros((20, 720, 1440), dtype=torch.float32, device=rec.device)
        need_tcwv = False
        for i, ch in enumerate(FCNV1_20_CHANNELS):
            idx = self.ch_idx.get(ch)
            if idx is not None and idx < rec.shape[0]:
                out[i] = rec[idx]
            elif ch == "tcwv":
                need_tcwv = True
        if need_tcwv:
            sp_idx = self.ch_idx.get("sp")
            sp_pa = rec[sp_idx] if (sp_idx is not None and sp_idx < rec.shape[0]) else None
            q37_idxs = [self.vmap.get(f"q_{lvl}") for lvl in ERA5_37_LEVELS]
            if all(q is not None and q < rec.shape[0] for q in q37_idxs):
                out[FCNV1_20_CHANNELS.index("tcwv")] = compute_tcwv(rec[q37_idxs], sp_pa=sp_pa, levels_hpa=ERA5_37_LEVELS)
            else:
                q_idxs = [self.vmap.get(f"q_{lvl}") for lvl in PRESSURE_LEVELS]
                if all(q is not None and q < rec.shape[0] for q in q_idxs):
                    out[FCNV1_20_CHANNELS.index("tcwv")] = compute_tcwv(rec[q_idxs], sp_pa=sp_pa, levels_hpa=PRESSURE_LEVELS)
        return out.cpu().numpy()


def predecode_v1(data_path, stats_dir, years, cache_dir, rank=0, world_size=1):
    os.makedirs(cache_dir, exist_ok=True)
    means, stds = load_v1_stats(stats_dir)
    valid_6h = ("T00:00:00.bin", "T06:00:00.bin", "T12:00:00.bin", "T18:00:00.bin")
    all_bins = []
    for yr in years:
        bins = sorted(glob.glob(os.path.join(data_path, str(yr), "*.bin")))
        all_bins.extend([b for b in bins if b.endswith(valid_6h)])
    my_bins = all_bins[rank::world_size]
    print(f"[Predecode FCNv1 | Rank {rank}/{world_size}] Assigned {len(my_bins)} files", flush=True)
    adapter = CRA5To20ChAdapter(device="cuda")
    t0 = time.time()
    for i, bp in enumerate(my_bins, 1):
        parent = os.path.basename(os.path.dirname(bp))
        base = os.path.basename(bp).replace(".bin", "_v1_norm.npy")
        cf = os.path.join(cache_dir, f"{parent}_{base}")
        if os.path.exists(cf):
            continue
        arr = adapter.decode_to_20ch(bp)
        norm = np.nan_to_num((arr - means) / (stds + 1e-12), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
        tmp = f"{cf}.{os.getpid()}.tmp.npy"
        np.save(tmp, norm)
        os.replace(tmp, cf)
        if i % 200 == 0 or i == len(my_bins):
            dt = max(0.1, time.time() - t0)
            print(f"[Rank {rank}] {i}/{len(my_bins)} ({100*i/len(my_bins):.1f}%) | {i/dt:.2f} f/s", flush=True)


class CRA5v1SequenceDataset(Dataset):
    def __init__(self, data_path, stats_dir, years, cache_dir, num_steps=2, stride=1):
        self.means, self.stds = load_v1_stats(stats_dir)
        self.cache_dir = cache_dir
        self.num_steps = num_steps
        self.adapter = None
        valid_6h = ("T00:00:00.bin", "T06:00:00.bin", "T12:00:00.bin", "T18:00:00.bin")
        self.seqs = []

        def parse_ts(p):
            return datetime.strptime(os.path.splitext(os.path.basename(p))[0], "%Y-%m-%dT%H:%M:%S")

        for yr in years:
            bins = [b for b in sorted(glob.glob(os.path.join(data_path, str(yr), "*.bin"))) if b.endswith(valid_6h)]
            yr_seqs = []
            for idx in range(len(bins) - num_steps):
                seq = tuple(bins[idx + k] for k in range(num_steps + 1))
                if all(parse_ts(seq[k + 1]) - parse_ts(seq[k]) == timedelta(hours=6) for k in range(num_steps)):
                    yr_seqs.append(seq)
            self.seqs.extend(yr_seqs[::stride])
        print(f"[CRA5v1Dataset] {len(self.seqs)} {num_steps}-step sequences across {years}", flush=True)

    def _load(self, bp):
        parent = os.path.basename(os.path.dirname(bp))
        base = os.path.basename(bp).replace(".bin", "_v1_norm.npy")
        cf = os.path.join(self.cache_dir, f"{parent}_{base}")
        if os.path.exists(cf):
            return torch.from_numpy(np.load(cf).astype(np.float32))
        if self.adapter is None:
            self.adapter = CRA5To20ChAdapter(device="cuda")
        arr = self.adapter.decode_to_20ch(bp)
        norm = np.nan_to_num((arr - self.means) / (self.stds + 1e-12), nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(norm.astype(np.float32))

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        x0 = self._load(seq[0])
        ys = torch.stack([self._load(seq[k + 1]) for k in range(self.num_steps)], dim=0)
        return x0, ys


def detect_afno_depth(state_dict):
    idxs = set()
    for k in state_dict:
        ck = k[7:] if k.startswith("module.") else k
        if ck.startswith("blocks."):
            p = ck.split(".")
            if len(p) > 1 and p[1].isdigit():
                idxs.add(int(p[1]))
    return max(idxs) + 1


def load_afno(ckpt_path, device, is_teacher=False):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    clean_sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())
    depth = detect_afno_depth(clean_sd)
    params = SimpleNamespace(
        patch_size=8,
        in_channels=20,
        out_channels=20,
        N_in_channels=20,
        N_out_channels=20,
        num_blocks=8,
        depth=depth,
        img_size=(720, 1440),
    )
    model = AFNONet(params, img_size=(720, 1440), patch_size=(8, 8), in_chans=20, out_chans=20, embed_dim=768, depth=depth).to(device)
    model.load_state_dict(clean_sd, strict=False)
    if is_teacher:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model, depth


def run_ar_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, depth = load_afno(args.student_ckpt, device, is_teacher=False)
    teacher = None
    if args.mode == "kd":
        teacher, _ = load_afno(args.teacher_ckpt, device, is_teacher=True)

    ds = CRA5v1SequenceDataset(args.data_path, args.stats_dir, args.train_years, args.cache_dir, num_steps=2, stride=args.stride)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"=== [FCNv1 AR-2Step] {args.run_name} | Depth={depth} | Mode={args.mode.upper()} | Epochs={args.epochs} ===", flush=True)
    for ep in range(1, args.epochs + 1):
        student.train()
        t0 = time.time()
        run_loss = 0.0
        for step, (x0, y_seq) in enumerate(loader, 1):
            x0 = x0.to(device, non_blocking=True)
            y1 = y_seq[:, 0].to(device, non_blocking=True)
            y2 = y_seq[:, 1].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p1 = student(x0)
                p2 = student(p1)
                if args.mode == "kd":
                    with torch.no_grad():
                        t1 = teacher(x0)
                        t2 = teacher(t1)
                    l1 = args.alpha * lat_mse(p1, t1) + (1.0 - args.alpha) * lat_mse(p1, y1)
                    l2 = args.alpha * lat_mse(p2, t2) + (1.0 - args.alpha) * lat_mse(p2, y2)
                else:
                    l1 = lat_mse(p1, y1)
                    l2 = lat_mse(p2, y2)
                loss = 0.5 * (l1 + l2)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()

            if step % 200 == 0 or step == len(loader):
                print(f"[{args.run_name} | Ep {ep}/{args.epochs} | Step {step}/{len(loader)}] AR-Loss={run_loss/step:.6f} | {time.time()-t0:.1f}s", flush=True)

        sched.step()
        out_ckpt = os.path.join(args.output_dir, f"{args.run_name}_ar_final.ckpt")
        torch.save({"model_state": student.state_dict(), "depth": depth, "epoch": ep, "mode": args.mode}, out_ckpt)
    print(f"[Saved] {out_ckpt}", flush=True)


@torch.no_grad()
def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    means, stds = load_v1_stats(args.stats_dir)
    means_t = torch.from_numpy(means).to(device)
    stds_t = torch.from_numpy(stds).to(device)
    tm_path = os.path.join(args.stats_dir, "time_means.npy")
    clim_phys = None
    if os.path.exists(tm_path):
        tm = np.load(tm_path)
        tm = (tm[0, :20, :720, :1440] if tm.ndim == 4 else tm[:20, :720, :1440]).astype(np.float32)
        clim_phys = torch.from_numpy(tm).to(device)

    ds = CRA5v1SequenceDataset(args.data_path, args.stats_dir, [2018], args.cache_dir, num_steps=args.rollout_steps, stride=1)
    idxs = np.linspace(0, len(ds) - 1, min(args.num_init_dates, len(ds)), dtype=int)
    w = get_lat_weights(720, device=device, dtype=torch.float32).squeeze(0).squeeze(0)

    rows = []
    for spec in args.models:
        label, ckpt_path = spec.split(":", 1)
        model, depth = load_afno(ckpt_path, device, is_teacher=True)
        accum = {(s, v): {"rmse": [], "acc": []} for s in range(1, args.rollout_steps + 1) for v in EVAL_VARS}
        for i in idxs:
            x0, y_seq = ds[int(i)]
            curr = x0.unsqueeze(0).to(device)
            y_seq = y_seq.to(device)
            for s in range(1, args.rollout_steps + 1):
                curr = model(curr)
                pred_p = curr.squeeze(0) * stds_t + means_t
                tgt_p = y_seq[s - 1] * stds_t + means_t
                for v in EVAL_VARS:
                    vi = EVAL_IDX[v]
                    rmse = torch.sqrt((((pred_p[vi] - tgt_p[vi]) ** 2) * w).mean()).item()
                    acc = float("nan")
                    if clim_phys is not None:
                        pa, ta = pred_p[vi] - clim_phys[vi], tgt_p[vi] - clim_phys[vi]
                        acc = ((w * pa * ta).sum() / torch.sqrt((w * pa * pa).sum() * (w * ta * ta).sum() + 1e-12)).item()
                    accum[(s, v)]["rmse"].append(rmse)
                    accum[(s, v)]["acc"].append(acc)
        for s in range(1, args.rollout_steps + 1):
            for v in EVAL_VARS:
                rows.append({"model": label, "depth": depth, "lead_hours": s * 6, "variable": v, "rmse": float(np.nanmean(accum[(s, v)]["rmse"])), "acc": float(np.nanmean(accum[(s, v)]["acc"]))})
        del model
        torch.cuda.empty_cache()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.output_dir, "rollout_metrics_v1_ar.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n[Saved] {out_csv}")
    d7 = df[(df["lead_hours"] == 168) & (df["variable"].isin(["z500", "t850", "t2m"]))]
    print("\n=== FCNv1 Day 7 (168h) Summary ===")
    print(d7.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--predecode-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--mode", choices=["kd", "ft"], default="kd")
    p.add_argument("--data-path", default="data/CRA5")
    p.add_argument("--stats-dir", default="data/stats")
    p.add_argument("--cache-dir", default=os.path.join(os.environ.get("TMPDIR", "./tmp_cache"), "cra5_v1_20ch_spmasked_fp16"))
    p.add_argument("--teacher-ckpt", default="weights/backbone.ckpt")
    p.add_argument("--student-ckpt", default=None)
    p.add_argument("--train-years", nargs="+", type=int, default=[2010, 2015, 2017, 2019])
    p.add_argument("--years", nargs="+", type=int, default=[2010, 2015, 2017, 2018, 2019])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--alpha", type=float, default=0.85)
    p.add_argument("--rollout-steps", type=int, default=28)
    p.add_argument("--num-init-dates", type=int, default=12)
    p.add_argument("--models", nargs="+", default=[])
    p.add_argument("--run-name", default="fcnv1_ar")
    p.add_argument("--output-dir", default="results")
    args = p.parse_args()

    if args.predecode_only:
        predecode_v1(args.data_path, args.stats_dir, args.years, args.cache_dir, args.rank, args.world_size)
    elif args.eval_only:
        run_eval(args)
    else:
        run_ar_training(args)
