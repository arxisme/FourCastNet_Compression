#!/bin/bash
#SBATCH --job-name=FCNv1_AR_3L
#SBATCH --output=a100_fcnv1_ar_3l_%j.out
#SBATCH --error=a100_fcnv1_ar_3l_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=82G

# === FourCastNet v1 (AFNO) 5-Epoch AR-2Step for 3L KD (GPU 0) + 3L FT (GPU 1) at batch_size=2 ===
cd "$TMPDIR" || exit 1
echo "Dual-A100 FCNv1 3L AR-2Step Job $SLURM_JOB_ID running on $(hostname) at $(date)"
df -h "$TMPDIR"
nvidia-smi

cp -r $HOME/projects/FourCastNetv1_AR/*.py ./
cp -r $HOME/projects/FourCastNetv1_AR/networks ./
cp -r $HOME/projects/FourCastNetv1_AR/utils ./
cp -r $HOME/projects/FourCastNetv1_AR/weights ./
mkdir -p ./data ./results
cp -r $HOME/projects/FourCastNetv1_AR/data/stats ./data/stats
ln -s "$HOME/projects/FourCastNetv2/data/CRA5" ./data/CRA5

cp $HOME/containers/FourCastNetv2.sif ./
export PYTHONPATH="$PWD:$HOME/projects/FourCastNetv2/vendor_pkgs"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_COMPILE_DISABLE=1
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"
OUT_PERSIST="$HOME/projects/FourCastNetv1_AR/results"
mkdir -p "$OUT_PERSIST"

# Step 0: Dual-GPU Pre-decode CRA5 -> normalized 20-ch FCNv1 FP16 cache
echo "=== [Step 0/2] Dual-GPU Pre-decoding CRA5 -> 20-ch FCNv1 FP16 Cache ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY ar_finetune_v1.py --predecode-only --data-path data/CRA5 --stats-dir data/stats --rank 0 --world-size 2 &
PID_D0=$!
CUDA_VISIBLE_DEVICES=1 $RUN_PY ar_finetune_v1.py --predecode-only --data-path data/CRA5 --stats-dir data/stats --rank 1 --world-size 2 &
PID_D1=$!
wait $PID_D0
wait $PID_D1

# Step 1: Parallel 5-Epoch AR-2Step at batch_size=2 (~20 GB VRAM on A100-40GB)
echo "=== [Step 1/2] Parallel 5-Epoch AR-2Step (GPU0: 3L KD | GPU1: 3L FT, batch_size=2) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY ar_finetune_v1.py \
    --mode kd \
    --student-ckpt weights/pruned_3_layer_kd_epoch_20.ckpt \
    --teacher-ckpt weights/backbone.ckpt \
    --epochs 5 \
    --batch-size 2 \
    --lr 1e-5 \
    --alpha 0.85 \
    --run-name pruned_3L_kd_4yr \
    --output-dir "$OUT_PERSIST" &
PID_G0=$!

CUDA_VISIBLE_DEVICES=1 $RUN_PY ar_finetune_v1.py \
    --mode ft \
    --student-ckpt weights/pruned_3_layer_epoch_20.ckpt \
    --epochs 5 \
    --batch-size 2 \
    --lr 1e-5 \
    --run-name pruned_3L_ft_4yr \
    --output-dir "$OUT_PERSIST" &
PID_G1=$!

wait $PID_G0
wait $PID_G1

# Step 2: Unified 7-Day (28-step) 2018 Rollout Evaluation across all 7 models (Backbone + 3L + 6L)
echo "=== [Step 2/2] Unified 7-Day (168h) 2018 Rollout Evaluation (All 7 FCNv1 Models) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY ar_finetune_v1.py \
    --eval-only \
    --data-path data/CRA5 \
    --stats-dir data/stats \
    --rollout-steps 28 \
    --num-init-dates 12 \
    --models \
        "Backbone_12L:weights/backbone.ckpt" \
        "3L_KD_1Step:weights/pruned_3_layer_kd_epoch_20.ckpt" \
        "3L_KD_AR:$OUT_PERSIST/pruned_3L_kd_4yr_ar_final.ckpt" \
        "3L_FT_1Step:weights/pruned_3_layer_epoch_20.ckpt" \
        "3L_FT_AR:$OUT_PERSIST/pruned_3L_ft_4yr_ar_final.ckpt" \
        "6L_KD_1Step:weights/pruned_6_layer_kd_epoch_20.ckpt" \
        "6L_KD_AR:$OUT_PERSIST/pruned_6L_kd_4yr_ar_final.ckpt" \
        "6L_FT_1Step:weights/pruned_6_layer_epoch_20.ckpt" \
        "6L_FT_AR:$OUT_PERSIST/pruned_6L_ft_4yr_ar_final.ckpt" \
    --output-dir "$OUT_PERSIST/eval_v1_ar_all9_fixed"

echo "Dual-A100 FCNv1 3L AR-2Step Job $SLURM_JOB_ID completed at $(date)"
