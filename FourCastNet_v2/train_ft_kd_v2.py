"""
train_ft_kd_v2.py
=================
Unified Fine-Tuning (FT) and Knowledge Distillation (KD) Pipeline for FourCastNet v2.

Designed specifically for the IIT Guwahati CSE Computation Cluster:
  - Runs on `gpu-H100` (offline) with `--backend cra5` (decoding CRA5 `.bin` files and
    caching FP16 states in `$TMPDIR` on Epoch 1 so Epochs 2..20 run at full NVMe speed).
  - Runs on `gpu-A100` (gpu0 / gpu7) with `--backend h5` (using raw 73-channel ERA5
    streamed from ARCO-ERA5 into `$TMPDIR`).
  - Enforces strict `$HOME` quota protection (50 GB soft / 200 GB hard limit):
    saves only `best_<model>.ckpt` and `last_<model>.ckpt` (plus per-epoch CSV logs)
    into `./results/` instead of dumping 20 multi-GB epoch checkpoints.
"""

import argparse
import csv
import os
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from networks.sfnonet import load_fcnv2_model
from utils.channels_and_metrics import (
    EVAL_VAR_INDICES,
    compute_weighted_rmse,
    knowledge_distillation_loss,
    latitude_weighted_mse,
)
from utils.data_backends import ERA5v2Dataset, load_normalization_stats


@torch.no_grad()
def quick_validation_benchmark(model, val_dataset, stats_dir, device, max_samples=16):
    """
    Runs a quick 1-step validation check on out-of-sample 2018 states after each epoch
    and returns Z500 RMSE (m^2/s^2), T850 RMSE (K), T2M RMSE (K), and average latency (ms).
    """
    model.eval()
    means, stds = load_normalization_stats(stats_dir)
    means_t = torch.from_numpy(means).to(device).float()
    stds_t = torch.from_numpy(stds).to(device).float()

    z500_idx = EVAL_VAR_INDICES["z500"]
    t850_idx = EVAL_VAR_INDICES["t850"]
    t2m_idx = EVAL_VAR_INDICES["t2m"]

    n_eval = min(len(val_dataset), max_samples)
    step_stride = max(1, len(val_dataset) // n_eval)

    z500_rmses, t850_rmses, t2m_rmses, latencies = [], [], [], []
    for idx in range(0, len(val_dataset), step_stride)[:n_eval]:
        x, true_y = val_dataset[idx]
        x = x.unsqueeze(0).to(device).float()
        true_y = true_y.unsqueeze(0).to(device).float()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        pred_y = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.time() - t0) * 1000.0)

        pred_phys = pred_y * stds_t + means_t
        true_phys = true_y * stds_t + means_t

        z500_rmses.append(compute_weighted_rmse(pred_phys[:, z500_idx], true_phys[:, z500_idx]))
        t850_rmses.append(compute_weighted_rmse(pred_phys[:, t850_idx], true_phys[:, t850_idx]))
        t2m_rmses.append(compute_weighted_rmse(pred_phys[:, t2m_idx], true_phys[:, t2m_idx]))

    model.train()
    return (
        sum(z500_rmses) / max(1, len(z500_rmses)),
        sum(t850_rmses) / max(1, len(t850_rmses)),
        sum(t2m_rmses) / max(1, len(t2m_rmses)),
        sum(latencies) / max(1, len(latencies)),
    )


def train_model_v2(
    mode: str,
    student_ckpt: str,
    teacher_ckpt: str,
    config_path: str,
    model_name: str,
    train_dataset: ERA5v2Dataset,
    val_dataset: ERA5v2Dataset,
    stats_dir: str,
    results_dir: str,
    epochs: int = 20,
    lr: float = 1e-4,
    alpha: float = 0.7,
    teacher_fp16: bool = False,
    scheduler_type: str = "step",
    batch_size: int = 1,
    ar_epochs: int = 0,
    ar_dataset: ERA5v2Dataset = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(results_dir, f"{mode.upper()}_{model_name}")
    os.makedirs(out_dir, exist_ok=True)

    teacher = None
    if mode.lower() == "kd":
        print(f"\n[KD v2] Loading Frozen Teacher Backbone ({teacher_ckpt})...")
        teacher = load_fcnv2_model(
            ckpt_path=teacher_ckpt,
            config_path=config_path,
            device=device,
            is_teacher=True,
            pure_fp16=teacher_fp16,
            spectral_fp32_upcast=True,
        )

    print(f"[{mode.upper()} v2] Loading Student Model ({model_name} from {student_ckpt})...")
    last_ckpt_path = os.path.join(out_dir, f"{model_name}_last.ckpt")
    best_ckpt_path = os.path.join(out_dir, f"{model_name}_best.ckpt")
    resume_ckpt = last_ckpt_path if os.path.exists(last_ckpt_path) else student_ckpt

    student = load_fcnv2_model(
        ckpt_path=resume_ckpt,
        config_path=config_path,
        device=device,
        is_teacher=False,
        pure_fp16=False,
    )
    student.train()

    start_epoch = 0
    best_z500_rmse = float("inf")
    if os.path.exists(last_ckpt_path):
        saved_meta = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        start_epoch = int(saved_meta.get("epoch", 0))
        print(f"  [Resume] Resuming {model_name} from Epoch {start_epoch}/{epochs} ({last_ckpt_path})")

    csv_log_path = os.path.join(out_dir, f"{model_name}_training_log.csv")
    if os.path.exists(csv_log_path) and start_epoch > 0:
        with open(csv_log_path, "r") as rf:
            for row in list(csv.reader(rf))[1:]:
                if len(row) >= 5:
                    try:
                        best_z500_rmse = min(best_z500_rmse, float(row[4]))
                    except ValueError:
                        pass

    optimizer = optim.Adam(student.parameters(), lr=lr)
    if scheduler_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.01)
    else:
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 2), gamma=0.1)
    for _ in range(min(start_epoch, epochs)):
        scheduler.step()

    # Use 4 asynchronous CPU workers once the CRA5 FP16 cache is populated on local SSD!
    cached_ready = train_dataset.is_fully_cached()
    num_workers = 4 if cached_ready else 0
    print(f"[DataLoader] Cache populated={cached_ready} -> using num_workers={num_workers}, batch_size={batch_size}, scheduler={scheduler_type}")
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    home_results_dir = os.path.expanduser(f"~/projects/FourCastNetv2/results/{mode.upper()}_{model_name}")
    os.makedirs(home_results_dir, exist_ok=True)

    file_mode = "a" if (start_epoch > 0 and os.path.exists(csv_log_path)) else "w"
    with open(csv_log_path, file_mode, newline="") as csv_f:
        writer = csv.writer(csv_f)
        if file_mode == "w":
            writer.writerow([
                "epoch", "avg_total_loss", "avg_true_loss", "avg_teacher_loss",
                "val_z500_rmse", "val_t850_rmse", "val_t2m_rmse", "latency_ms"
            ])

        for epoch in range(start_epoch, epochs):
            tot_loss_sum, true_loss_sum, teach_loss_sum = 0.0, 0.0, 0.0
            for step, (x, true_y) in enumerate(loader):
                x = x.to(device, dtype=torch.float32, non_blocking=True)
                true_y = true_y.to(device, dtype=torch.float32, non_blocking=True)

                optimizer.zero_grad()
                student_pred = student(x)

                if mode.lower() == "kd":
                    with torch.no_grad():
                        t_in = x.half() if teacher_fp16 else x
                        teacher_pred = teacher(t_in).float()
                    loss, t_loss, kd_loss = knowledge_distillation_loss(
                        student_pred, teacher_pred, true_y, alpha=alpha
                    )
                else:
                    loss = latitude_weighted_mse(student_pred, true_y)
                    t_loss = loss
                    kd_loss = torch.tensor(0.0, device=device)

                if not torch.isfinite(loss):
                    print(f"[Warning] Non-finite loss at Epoch {epoch+1} Step {step}; skipping optimizer step.")
                    optimizer.zero_grad()
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                optimizer.step()

                tot_loss_sum += loss.item()
                true_loss_sum += t_loss.item()
                teach_loss_sum += kd_loss.item()

                if step % 100 == 0:
                    print(
                        f"Epoch [{epoch+1}/{epochs}], Step [{step}/{len(loader)}], "
                        f"Total Loss: {loss.item():.6f} (True: {t_loss.item():.6f}, Teach: {kd_loss.item():.6f})"
                    )

            scheduler.step()
            n_steps = max(1, len(loader))
            avg_tot = tot_loss_sum / n_steps
            avg_true = true_loss_sum / n_steps
            avg_teach = teach_loss_sum / n_steps

            # Run 1-step validation benchmark
            z500_rmse, t850_rmse, t2m_rmse, lat_ms = quick_validation_benchmark(
                student, val_dataset, stats_dir, device
            )
            print(
                f"\n--- Epoch {epoch+1}/{epochs} Summary ({model_name}) ---\n"
                f"Avg Loss: {avg_tot:.6f} | Val Z500 RMSE: {z500_rmse:.2f} m^2/s^2 | "
                f"Val T850 RMSE: {t850_rmse:.3f} K | Val T2M RMSE: {t2m_rmse:.3f} K | "
                f"Avg Latency: {lat_ms:.2f} ms\n"
            )

            writer.writerow([
                epoch + 1, f"{avg_tot:.6f}", f"{avg_true:.6f}", f"{avg_teach:.6f}",
                f"{z500_rmse:.4f}", f"{t850_rmse:.4f}", f"{t2m_rmse:.4f}", f"{lat_ms:.2f}"
            ])
            csv_f.flush()

            # Quota-Safe Checkpoint Policy: only overwrite `last.ckpt` and `best.ckpt`!
            import shutil
            torch.save(
                {"model_state": student.state_dict(), "epoch": epoch + 1, "num_layers": len(student.blocks)},
                last_ckpt_path,
            )
            shutil.copy2(last_ckpt_path, os.path.join(home_results_dir, os.path.basename(last_ckpt_path)))
            shutil.copy2(csv_log_path, os.path.join(home_results_dir, os.path.basename(csv_log_path)))

            if z500_rmse < best_z500_rmse:
                best_z500_rmse = z500_rmse
                torch.save(
                    {"model_state": student.state_dict(), "epoch": epoch + 1, "num_layers": len(student.blocks)},
                    best_ckpt_path,
                )
                shutil.copy2(best_ckpt_path, os.path.join(home_results_dir, os.path.basename(best_ckpt_path)))
                print(f"  [Saved New Best Checkpoint] -> {best_ckpt_path} (Z500 RMSE: {best_z500_rmse:.2f})")

        # Optional Phase 2: 2-Step Autoregressive Rollout KD/FT to suppress multi-step compounding drift
        if ar_epochs > 0 and ar_dataset is not None:
            # Free Phase-1 optimizer states (~3.5 GB) before creating Phase-2 AR optimizer
            del optimizer, scheduler
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"\n{'=' * 65}\nStarting Phase 2: {ar_epochs} Epochs of 2-Step Autoregressive {mode.upper()} ({model_name})\n{'=' * 65}")
            ar_start = max(0, start_epoch - epochs)
            if ar_start == 0 and os.path.exists(best_ckpt_path):
                best_sd = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                student.load_state_dict(best_sd.get("model_state", best_sd))
                print(f"  [Phase 2] Loaded best Phase-1 checkpoint from {best_ckpt_path}")

            ar_lr = lr * 0.1
            ar_optimizer = optim.Adam(student.parameters(), lr=ar_lr)
            ar_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                ar_optimizer, T_max=max(1, ar_epochs), eta_min=lr * 0.005
            )
            for _ in range(ar_start):
                ar_scheduler.step()

            ar_loader = DataLoader(
                ar_dataset,
                batch_size=1,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(num_workers > 0),
                prefetch_factor=2 if num_workers > 0 else None,
            )

            import shutil
            ar_final_path = os.path.join(out_dir, f"{model_name}_ar_final.ckpt")
            for ar_ep in range(ar_start, ar_epochs):
                global_ep = epochs + ar_ep
                tot_loss_sum, true_loss_sum, teach_loss_sum = 0.0, 0.0, 0.0
                for step, (x0, y1, y2) in enumerate(ar_loader):
                    x0 = x0.to(device, dtype=torch.float32, non_blocking=True)
                    y1 = y1.to(device, dtype=torch.float32, non_blocking=True)
                    y2 = y2.to(device, dtype=torch.float32, non_blocking=True)

                    ar_optimizer.zero_grad()
                    pred1 = student(x0)
                    pred2 = student(pred1)

                    if mode.lower() == "kd":
                        with torch.no_grad():
                            t_in = x0.half() if teacher_fp16 else x0
                            t1 = teacher(t_in).float()
                            t2 = teacher(t1.half() if teacher_fp16 else t1).float()
                        l1, tr1, kd1 = knowledge_distillation_loss(pred1, t1, y1, alpha=alpha)
                        l2, tr2, kd2 = knowledge_distillation_loss(pred2, t2, y2, alpha=alpha)
                        loss = 0.5 * (l1 + l2)
                        t_loss = 0.5 * (tr1 + tr2)
                        kd_loss = 0.5 * (kd1 + kd2)
                    else:
                        l1 = latitude_weighted_mse(pred1, y1)
                        l2 = latitude_weighted_mse(pred2, y2)
                        loss = 0.5 * (l1 + l2)
                        t_loss = loss
                        kd_loss = torch.tensor(0.0, device=device)

                    if not torch.isfinite(loss):
                        ar_optimizer.zero_grad()
                        continue

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    ar_optimizer.step()

                    tot_loss_sum += loss.item()
                    true_loss_sum += t_loss.item()
                    teach_loss_sum += kd_loss.item()

                    if step % 200 == 0:
                        print(
                            f"[AR-2Step] Epoch [{global_ep+1}/{epochs+ar_epochs}], Step [{step}/{len(ar_loader)}], "
                            f"Total Loss: {loss.item():.6f} (True: {t_loss.item():.6f}, Teach: {kd_loss.item():.6f})"
                        )

                ar_scheduler.step()
                n_steps = max(1, len(ar_loader))
                avg_tot = tot_loss_sum / n_steps
                avg_true = true_loss_sum / n_steps
                avg_teach = teach_loss_sum / n_steps

                z500_rmse, t850_rmse, t2m_rmse, lat_ms = quick_validation_benchmark(
                    student, val_dataset, stats_dir, device
                )
                print(
                    f"\n--- [AR-2Step] Epoch {global_ep+1}/{epochs+ar_epochs} Summary ({model_name}) ---\n"
                    f"Avg Loss: {avg_tot:.6f} | Val Z500 RMSE: {z500_rmse:.2f} m^2/s^2 | "
                    f"Val T850 RMSE: {t850_rmse:.3f} K | Val T2M RMSE: {t2m_rmse:.3f} K | "
                    f"Avg Latency: {lat_ms:.2f} ms\n"
                )

                writer.writerow([
                    global_ep + 1, f"{avg_tot:.6f}", f"{avg_true:.6f}", f"{avg_teach:.6f}",
                    f"{z500_rmse:.4f}", f"{t850_rmse:.4f}", f"{t2m_rmse:.4f}", f"{lat_ms:.2f}"
                ])
                csv_f.flush()

                torch.save(
                    {"model_state": student.state_dict(), "epoch": global_ep + 1, "num_layers": len(student.blocks)},
                    last_ckpt_path,
                )
                torch.save(
                    {"model_state": student.state_dict(), "epoch": global_ep + 1, "num_layers": len(student.blocks)},
                    ar_final_path,
                )
                shutil.copy2(ar_final_path, os.path.join(home_results_dir, os.path.basename(ar_final_path)))
                shutil.copy2(csv_log_path, os.path.join(home_results_dir, os.path.basename(csv_log_path)))

                if z500_rmse < best_z500_rmse:
                    best_z500_rmse = z500_rmse
                    torch.save(
                        {"model_state": student.state_dict(), "epoch": global_ep + 1, "num_layers": len(student.blocks)},
                        best_ckpt_path,
                    )
                    shutil.copy2(best_ckpt_path, os.path.join(home_results_dir, os.path.basename(best_ckpt_path)))
                    print(f"  [Saved New Best Checkpoint (AR)] -> {best_ckpt_path} (Z500 RMSE: {best_z500_rmse:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-Tuning & Knowledge Distillation for FourCastNet v2")
    parser.add_argument("--mode", choices=["kd", "ft"], default="kd")
    parser.add_argument("--backend", choices=["cra5", "h5", "synthetic"], default="cra5")
    parser.add_argument("--data-path", nargs="+", default=["data/CRA5"])
    parser.add_argument("--val-data-path", default="data/CRA5")
    parser.add_argument("--stats-dir", default="data/stats")
    parser.add_argument("--teacher-ckpt", default="weights/backbone_v2.ckpt")
    parser.add_argument("--config", default="weights/config.json")
    parser.add_argument("--student-ckpts", nargs="+", default=[
        "weights/pruned/pruned_2_layer.ckpt",
        "weights/pruned/pruned_4_layer.ckpt",
    ])
    parser.add_argument("--train-years", nargs="+", type=int, default=[2010, 2015, 2017, 2019])
    parser.add_argument("--val-year", type=int, default=2018)
    parser.add_argument("--stride", type=int, default=1, help="Temporal stride across training samples")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--ar-epochs", type=int, default=0, help="Additional 2-step autoregressive KD/FT epochs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=["step", "cosine"], default="step")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.7, help="Weight on Teacher KD loss")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    train_ds = ERA5v2Dataset(
        backend=args.backend,
        data_paths=args.data_path if len(args.data_path) > 1 else args.data_path[0],
        years=args.train_years,
        stats_dir=args.stats_dir,
        stride=args.stride,
        num_steps=1,
    )
    ar_ds = None
    if args.ar_epochs > 0:
        ar_ds = ERA5v2Dataset(
            backend=args.backend,
            data_paths=args.data_path if len(args.data_path) > 1 else args.data_path[0],
            years=args.train_years,
            stats_dir=args.stats_dir,
            stride=args.stride,
            num_steps=2,
        )
    val_ds = ERA5v2Dataset(
        backend=args.backend,
        data_paths=args.val_data_path,
        years=[args.val_year],
        stats_dir=args.stats_dir,
        stride=max(4, args.stride),
    )

    for s_ckpt in args.student_ckpts:
        if not os.path.exists(s_ckpt) and args.backend != "synthetic":
            print(f"[Skip] Student checkpoint not found: {s_ckpt}")
            continue
        base_name = os.path.splitext(os.path.basename(s_ckpt))[0]
        span_tag = f"{len(args.train_years)}yr"
        model_tag = f"{base_name}_{args.mode}_{span_tag}"
        print(f"\n{'=' * 65}\nStarting {args.mode.upper()} for {model_tag} (Years: {args.train_years})\n{'=' * 65}")
        train_model_v2(
            mode=args.mode,
            student_ckpt=s_ckpt,
            teacher_ckpt=args.teacher_ckpt,
            config_path=args.config,
            model_name=model_tag,
            train_dataset=train_ds,
            val_dataset=val_ds,
            stats_dir=args.stats_dir,
            results_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            alpha=args.alpha,
            scheduler_type=args.scheduler,
            batch_size=args.batch_size,
            ar_epochs=args.ar_epochs,
            ar_dataset=ar_ds,
        )
