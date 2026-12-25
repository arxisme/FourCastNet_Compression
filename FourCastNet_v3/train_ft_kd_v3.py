"""
train_ft_kd_v3.py
=================
Knowledge Distillation (Paired-Noise KD) and Fine-Tuning (FT) Recovery Script
for Structurally Pruned FourCastNet v3 (Keep-6 / Keep-4).

Three-stage training support:
  Stage 1 (1-Step Paired-Noise KD / FT, E=1):
    Feeds the exact same `(u_n, x_zen, z_n, x_static)` into both the frozen 10-block
    FCN3 teacher and the pruned 6-block/4-block student. Transfers both spatial sharpness
    and probabilistic spread at 1x compute/VRAM (4x cheaper than E=4 CRPS).
  Stage 2 (Optional CRPS Polish, `--crps-epochs > 0`):
    Trains with Spatial CRPS + 0.1 * Spectral CRPS across `--crps-ensemble-size` members
    (matching official FCN3 training) to lock in ensemble spread-skill calibration.
  Stage 3 (Optional 2-Step Autoregressive Polish, `--ar-epochs > 0`):
    2-step autoregressive rollout unrolling with fresh spherical noise `z_{n+1}` and
    updated solar zenith `xzen_{n+1}` at step 2.
"""

import argparse
import json
import os
import time
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from networks.fcn3_loader import load_fcn3_model
from utils.channels_and_metrics_v3 import (
    latitude_weighted_mse,
    paired_noise_kd_loss,
    spatial_crps_loss,
    spectral_crps_loss,
)
from utils.data_backends_v3 import ERA5v3Dataset
from utils.spherical_aux import (
    SphericalDiffusionNoiseSampler,
    assemble_fcn3_input,
    compute_cos_zenith_angle,
    load_static_aux_channels,
)


def build_optimizer(model, lr: float, weight_decay: float, opt_name: str, freeze_sfno: bool = False):
    if freeze_sfno:
        for idx, blk in enumerate(model.blocks):
            if hasattr(blk, "global_conv"):
                print(f"[Train v3] Freezing Global SFNO block blocks.{idx}")
                for p in blk.parameters():
                    p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params) / 1e6
    print(f"[Train v3] Trainable parameters: {n_train:.2f}M | Optimizer: {opt_name} | LR: {lr:.2e}")

    if opt_name == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=weight_decay)
        except ImportError:
            print("[Warning] bitsandbytes not installed; falling back to torch.optim.AdamW.")

    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def make_cos_zenith_batch(ts_batch, device):
    zen_list = [compute_cos_zenith_angle(datetime.fromisoformat(ts), device=str(device)) for ts in ts_batch]
    return torch.stack(zen_list, dim=0)  # (B, 1, H, W)


def save_student_checkpoint(model, path, meta: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"model_state": model.state_dict()}
    payload.update(meta)
    torch.save(payload, path)


def train_v3(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    with open(args.config, "r") as f:
        cfg = json.load(f)

    run_name = args.run_name or f"{args.mode.upper()}_{os.path.splitext(os.path.basename(args.student_ckpt))[0]}"
    out_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load Student (and Teacher if KD mode)
    student = load_fcn3_model(
        ckpt_path=args.student_ckpt,
        config_path=args.student_config or args.config,
        device=device,
        is_teacher=False,
        checkpointing_level=args.checkpointing_level,
        fused_disco=True,
    )
    teacher = None
    if args.mode == "kd":
        teacher = load_fcn3_model(
            ckpt_path=args.teacher_ckpt,
            config_path=args.config,
            device=device,
            is_teacher=True,
            checkpointing_level=0,
            fused_disco=True,
        )

    static_3 = load_static_aux_channels(args.stats_dir).to(device)
    kT_list = cfg.get("input_noise", {}).get("kT", None)
    noise_sampler = SphericalDiffusionNoiseSampler(kT_list=kT_list, device=str(device))

    # 2. Datasets & Loaders (1-Step)
    train_ds = ERA5v3Dataset(
        backend=args.backend,
        data_paths=args.data_path,
        years=args.train_years,
        stats_dir=args.stats_dir,
        config_path=args.config,
        stride=args.stride,
        num_steps=1,
        use_cache=(not args.no_cache),
    )
    val_ds = ERA5v3Dataset(
        backend=args.backend,
        data_paths=args.val_data_path or args.data_path,
        years=[args.val_year],
        stats_dir=args.stats_dir,
        config_path=args.config,
        stride=max(8, args.stride),
        num_steps=1,
        use_cache=(not args.no_cache),
    )
    nw = 0 if args.no_cache else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, pin_memory=(nw > 0))

    optimizer = build_optimizer(student, args.lr, args.weight_decay, args.optimizer, freeze_sfno=args.freeze_sfno)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val_loss = float("inf")
    ckpt_meta = {
        "mode": args.mode,
        "alpha": args.alpha,
        "num_layers": len(student.blocks),
        "student_init": args.student_ckpt,
    }

    # --------------------------------------------------------------------------
    # Stage 1: 1-Step Paired-Noise KD or FT (E=1)
    # --------------------------------------------------------------------------
    if args.epochs > 0:
        print(f"\n=== [Stage 1/3] 1-Step {args.mode.upper()} ({args.epochs} epochs, E=1, AMP={amp_dtype}) ===")
    for epoch in range(1, args.epochs + 1):
        student.train()
        t0 = time.time()
        running_total, running_gt, running_kd = 0.0, 0.0, 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (x_norm, y_norm, ts_batch) in enumerate(train_loader, start=1):
            x_norm = x_norm.to(device, non_blocking=True)
            y_norm = y_norm.to(device, non_blocking=True)
            B = x_norm.shape[0]

            cos_z = make_cos_zenith_batch(ts_batch, device)
            noise_8 = noise_sampler.sample(batch_size=B)
            x_in = assemble_fcn3_input(x_norm, cos_z, noise_8, static_3)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = student(x_in)
                if args.mode == "kd":
                    with torch.no_grad():
                        teacher_pred = teacher(x_in)
                    loss, l_gt, l_kd = paired_noise_kd_loss(pred, teacher_pred, y_norm, alpha=args.alpha)
                else:
                    l_gt = latitude_weighted_mse(pred, y_norm)
                    l_kd = torch.zeros_like(l_gt)
                    loss = l_gt

            loss_scaled = loss / args.grad_accum
            scaler.scale(loss_scaled).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_total += loss.item()
            running_gt += l_gt.item()
            running_kd += l_kd.item()

            if step % args.log_every == 0 or step == len(train_loader):
                print(
                    f"[Ep {epoch:02d}/{args.epochs} | Step {step:04d}/{len(train_loader)}] "
                    f"Loss={running_total/step:.5f} (GT={running_gt/step:.5f}, KD={running_kd/step:.5f}) "
                    f"LR={optimizer.param_groups[0]['lr']:.2e} | {time.time()-t0:.1f}s"
                )

        scheduler.step()

        # Validation
        student.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_norm, y_norm, ts_batch in val_loader:
                x_norm = x_norm.to(device, non_blocking=True)
                y_norm = y_norm.to(device, non_blocking=True)
                cos_z = make_cos_zenith_batch(ts_batch, device)
                gen = torch.Generator(device=device).manual_seed(1234)
                noise_8 = noise_sampler.sample(batch_size=x_norm.shape[0], generator=gen)
                x_in = assemble_fcn3_input(x_norm, cos_z, noise_8, static_3)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = student(x_in)
                    val_loss += latitude_weighted_mse(pred, y_norm).item()
        val_loss /= max(1, len(val_loader))
        print(f"---> [Epoch {epoch:02d} Val] 1-Step Lat-MSE = {val_loss:.5f} (best={best_val_loss:.5f})")

        if not args.save_best_only:
            save_student_checkpoint(student, os.path.join(out_dir, f"{run_name}_latest.ckpt"), {**ckpt_meta, "epoch": epoch})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_student_checkpoint(student, os.path.join(out_dir, f"{run_name}_best.ckpt"), {**ckpt_meta, "epoch": epoch, "val_loss": val_loss})

    # Free Stage-1 optimizer state before CRPS/AR stages to maximize H100 VRAM headroom
    del optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sht_eval = None
    if args.crps_epochs > 0 or (args.ar_epochs > 0 and args.ar_crps):
        try:
            import torch_harmonics as th

            sht_eval = th.RealSHT(721, 1440, grid="equiangular").to(device)
        except ImportError:
            pass

    # --------------------------------------------------------------------------
    # Stage 2: Optional Probabilistic Spatial + Spectral CRPS Polish
    # --------------------------------------------------------------------------
    if args.crps_epochs > 0:
        print(f"\n=== [Stage 2/3] CRPS Polish ({args.crps_epochs} epochs, E={args.crps_ensemble_size}, spec_w={args.spectral_crps_weight}) ===")
        crps_opt = build_optimizer(student, args.lr * 0.5, args.weight_decay, args.optimizer, freeze_sfno=args.freeze_sfno)

        for ep in range(1, args.crps_epochs + 1):
            student.train()
            t0 = time.time()
            run_crps = 0.0
            crps_opt.zero_grad(set_to_none=True)
            for step, (x_norm, y_norm, ts_batch) in enumerate(train_loader, start=1):
                x_norm = x_norm.to(device, non_blocking=True)
                y_norm = y_norm.to(device, non_blocking=True)
                B = x_norm.shape[0]
                cos_z = make_cos_zenith_batch(ts_batch, device)

                ens_preds = []
                for _ in range(args.crps_ensemble_size):
                    noise_8 = noise_sampler.sample(batch_size=B)
                    x_in = assemble_fcn3_input(x_norm, cos_z, noise_8, static_3)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        ens_preds.append(student(x_in))
                ens_tensor = torch.stack(ens_preds, dim=0)  # (E, B, 72, H, W)

                loss = spatial_crps_loss(ens_tensor, y_norm)
                if sht_eval is not None and args.spectral_crps_weight > 0:
                    loss = loss + args.spectral_crps_weight * spectral_crps_loss(ens_tensor, y_norm, sht_eval)

                scaler.scale(loss / args.grad_accum).backward()
                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(crps_opt)
                    nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    scaler.step(crps_opt)
                    scaler.update()
                    crps_opt.zero_grad(set_to_none=True)

                run_crps += loss.item()
                if step % args.log_every == 0 or step == len(train_loader):
                    print(f"[CRPS Ep {ep}/{args.crps_epochs} | Step {step}/{len(train_loader)}] CRPS={run_crps/step:.5f} | {time.time()-t0:.1f}s")

            save_student_checkpoint(student, os.path.join(out_dir, f"{run_name}_crps_final.ckpt"), {**ckpt_meta, "stage": "crps", "epoch": ep})

        del crps_opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Stage 3: Optional 2-Step Autoregressive (AR-2Step) Polish
    # --------------------------------------------------------------------------
    if args.ar_epochs > 0:
        best_p = os.path.join(out_dir, f"{run_name}_best.ckpt")
        if args.epochs > 0 and args.crps_epochs == 0 and os.path.exists(best_p):
            b_ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
            student.load_state_dict(b_ckpt.get("model_state", b_ckpt), strict=False)
            print(f"[AR Stage] Reloaded best Stage-1 weights from {best_p} (val_loss={best_val_loss:.5f})")
        print(f"\n=== [Stage 3/3] 2-Step Autoregressive Polish ({args.ar_epochs} epochs) ===")
        ar_ds = ERA5v3Dataset(
            backend=args.backend,
            data_paths=args.data_path,
            years=args.train_years,
            stats_dir=args.stats_dir,
            config_path=args.config,
            stride=args.stride,
            num_steps=2,
            use_cache=(not args.no_cache),
        )
        ar_loader = DataLoader(ar_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=(nw > 0))
        ar_init_lr = args.lr * (0.25 if args.ar_crps else 0.1)
        ar_opt = build_optimizer(student, ar_init_lr, args.weight_decay, args.optimizer, freeze_sfno=args.freeze_sfno)
        ar_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ar_opt, T_max=max(1, args.ar_epochs), eta_min=args.lr * 0.05)
        print(f"[AR Stage] Mode={'AR-CRPS+KD' if (args.ar_crps and args.mode == 'kd') else ('AR-CRPS' if args.ar_crps else 'AR-MSE')} | Init LR={ar_init_lr:.2e}")

        for ep in range(1, args.ar_epochs + 1):
            student.train()
            t0 = time.time()
            run_ar, run_crps_c, run_kd_c = 0.0, 0.0, 0.0
            ar_opt.zero_grad(set_to_none=True)
            for step, (x0, y_seq, ts_seq) in enumerate(ar_loader, start=1):
                x0 = x0.to(device, non_blocking=True)
                y1 = y_seq[:, 0].to(device, non_blocking=True)
                y2 = y_seq[:, 1].to(device, non_blocking=True)
                B = x0.shape[0]

                cos_z0 = make_cos_zenith_batch(ts_seq[0], device)
                cos_z1 = make_cos_zenith_batch(ts_seq[1], device)

                if args.ar_crps:
                    z0_list = [noise_sampler.sample(batch_size=B) for _ in range(args.ar_ensemble_size)]
                    z1_list = [noise_sampler.sample(batch_size=B) for _ in range(args.ar_ensemble_size)]

                    # Precompute paired-noise teacher rollouts under no_grad first so teacher and
                    # student activation workspaces never overlap in H100 VRAM.
                    t_p1_list, t_p2_list = [], []
                    use_ar_kd = (args.mode == "kd" and teacher is not None and args.ar_kd_weight > 0)
                    if use_ar_kd:
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            for e_i in range(args.ar_ensemble_size):
                                tp1 = teacher(assemble_fcn3_input(x0, cos_z0, z0_list[e_i], static_3))
                                tp2 = teacher(assemble_fcn3_input(tp1, cos_z1, z1_list[e_i], static_3))
                                t_p1_list.append(tp1)
                                t_p2_list.append(tp2)

                    ens1_list, ens2_list = [], []
                    kd_mse_sum = 0.0
                    for e_i in range(args.ar_ensemble_size):
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            p1 = student(assemble_fcn3_input(x0, cos_z0, z0_list[e_i], static_3))
                            p2 = student(assemble_fcn3_input(p1, cos_z1, z1_list[e_i], static_3))
                            if use_ar_kd:
                                kd_mse_sum = kd_mse_sum + 0.5 * (
                                    latitude_weighted_mse(p1, t_p1_list[e_i]) + latitude_weighted_mse(p2, t_p2_list[e_i])
                                )
                        ens1_list.append(p1)
                        ens2_list.append(p2)

                    ens1 = torch.stack(ens1_list, dim=0)
                    ens2 = torch.stack(ens2_list, dim=0)
                    l1 = spatial_crps_loss(ens1, y1)
                    l2 = spatial_crps_loss(ens2, y2)
                    if sht_eval is not None and args.spectral_crps_weight > 0:
                        l1 = l1 + args.spectral_crps_weight * spectral_crps_loss(ens1, y1, sht_eval)
                        l2 = l2 + args.spectral_crps_weight * spectral_crps_loss(ens2, y2, sht_eval)
                    crps_term = 0.5 * (l1 + l2)
                    run_crps_c += crps_term.item()
                    if use_ar_kd:
                        kd_term = kd_mse_sum / args.ar_ensemble_size
                        run_kd_c += kd_term.item()
                        loss = crps_term + args.ar_kd_weight * kd_term
                    else:
                        loss = crps_term
                else:
                    z0 = noise_sampler.sample(batch_size=B)
                    z1 = noise_sampler.sample(batch_size=B)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        x_in0 = assemble_fcn3_input(x0, cos_z0, z0, static_3)
                        pred1 = student(x_in0)
                        x_in1 = assemble_fcn3_input(pred1, cos_z1, z1, static_3)
                        pred2 = student(x_in1)

                        if args.mode == "kd":
                            with torch.no_grad():
                                t_pred1 = teacher(x_in0)
                                t_pred2 = teacher(assemble_fcn3_input(t_pred1, cos_z1, z1, static_3))
                            l1, _, _ = paired_noise_kd_loss(pred1, t_pred1, y1, alpha=args.alpha)
                            l2, _, _ = paired_noise_kd_loss(pred2, t_pred2, y2, alpha=args.alpha)
                        else:
                            l1 = latitude_weighted_mse(pred1, y1)
                            l2 = latitude_weighted_mse(pred2, y2)
                        loss = 0.5 * (l1 + l2)

                scaler.scale(loss / args.grad_accum).backward()
                if step % args.grad_accum == 0 or step == len(ar_loader):
                    scaler.unscale_(ar_opt)
                    nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    scaler.step(ar_opt)
                    scaler.update()
                    ar_opt.zero_grad(set_to_none=True)

                run_ar += loss.item()
                if step % args.log_every == 0 or step == len(ar_loader):
                    extra = f" (CRPS={run_crps_c/step:.5f}, TeacherMSE={run_kd_c/step:.5f})" if args.ar_crps else ""
                    print(f"[AR Ep {ep}/{args.ar_epochs} | Step {step}/{len(ar_loader)}] AR-Loss={run_ar/step:.5f}{extra} LR={ar_opt.param_groups[0]['lr']:.2e} | {time.time()-t0:.1f}s")

            ar_sched.step()
            save_student_checkpoint(student, os.path.join(out_dir, f"{run_name}_ar_final.ckpt"), {**ckpt_meta, "stage": "ar2_crps" if args.ar_crps else "ar2", "epoch": ep})

    print(f"\n[Done] All FCN3 training stages complete -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paired-Noise KD & FT for Pruned FourCastNet v3")
    parser.add_argument("--mode", choices=["kd", "ft"], default="kd")
    parser.add_argument("--backend", choices=["cra5", "synthetic"], default="cra5")
    parser.add_argument("--data-path", default="data/CRA5")
    parser.add_argument("--val-data-path", default=None)
    parser.add_argument("--stats-dir", default="weights")
    parser.add_argument("--teacher-ckpt", default="weights/backbone_v3.tar")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--student-ckpt", default="weights/pruned/pruned_keep6_local_alt.ckpt")
    parser.add_argument("--student-config", default="weights/pruned/pruned_keep6_local_alt_config.json")
    parser.add_argument("--train-years", nargs="+", type=int, default=[2010, 2015, 2017, 2019])
    parser.add_argument("--val-year", type=int, default=2018)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--crps-epochs", type=int, default=2)
    parser.add_argument("--crps-ensemble-size", type=int, default=4)
    parser.add_argument("--spectral-crps-weight", type=float, default=0.1)
    parser.add_argument("--ar-epochs", type=int, default=2)
    parser.add_argument("--ar-crps", action="store_true", help="Use fair Spatial+Spectral CRPS during 2-step AR stage")
    parser.add_argument("--ar-ensemble-size", type=int, default=2)
    parser.add_argument("--ar-kd-weight", type=float, default=1.0, help="Weight on Paired-Noise Teacher Lat-MSE alongside AR-CRPS")
    parser.add_argument("--save-best-only", action="store_true", help="Skip duplicate _latest.ckpt to conserve /userhome quota")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default="adamw")
    parser.add_argument("--checkpointing-level", type=int, default=3)
    parser.add_argument("--freeze-sfno", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Decode CRA5 on-the-fly without writing FP16 cache to /scratch")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    train_v3(args)
