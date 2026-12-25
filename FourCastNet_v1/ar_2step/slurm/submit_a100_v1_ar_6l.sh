#!/bin/bash
#SBATCH --job-name=FCNv1_AR_6L
#SBATCH --output=a100_fcnv1_ar_6l_%j.out
#SBATCH --error=a100_fcnv1_ar_6l_%j.err
#SBATCH --time=08:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=82G

# === FourCastNet v1 (AFNO) 5-Epoch AR-2Step for 6L KD (GPU 0) + 6L FT (GPU 1) with 37-lvl sp-masked tcwv ===
cd "$TMPDIR" || exit 1
echo "Dual-A100 FCNv1 6L AR-2Step Job $SLURM_JOB_ID running on $(hostname) at $(date)"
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

# Step 0: Dual-GPU Pre-decode CRA5 -> normalized 20-ch FCNv1 FP16 cache (37-lvl sp-masked tcwv)
echo "=== [Step 0/2] Dual-GPU Pre-decoding CRA5 -> 20-ch FCNv1 FP16 Cache (sp-masked tcwv) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY ar_finetune_v1.py --predecode-only --data-path data/CRA5 --stats-dir data/stats --rank 0 --world-size 2 &
PID_D0=$!
CUDA_VISIBLE_DEVICES=1 $RUN_PY ar_finetune_v1.py --predecode-only --data-path data/CRA5 --stats-dir data/stats --rank 1 --world-size 2 &
PID_D1=$!
wait $PID_D0
wait $PID_D1

# Step 1: Parallel 5-Epoch AR-2Step at batch_size=4
echo "=== [Step 1/2] Parallel 5-Epoch AR-2Step (GPU0: 6L KD | GPU1: 6L FT, batch_size=4) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY ar_finetune_v1.py \
    --mode kd \
    --student-ckpt weights/pruned_6_layer_kd_epoch_20.ckpt \
    --teacher-ckpt weights/backbone.ckpt \
    --epochs 5 \
    --batch-size 4 \
    --lr 1e-5 \
    --alpha 0.85 \
    --run-name pruned_6L_kd_4yr \
    --output-dir "$OUT_PERSIST" &
PID_G0=$!

CUDA_VISIBLE_DEVICES=1 $RUN_PY ar_finetune_v1.py \
    --mode ft \
    --student-ckpt weights/pruned_6_layer_epoch_20.ckpt \
    --epochs 5 \
    --batch-size 4 \
    --lr 1e-5 \
    --run-name pruned_6L_ft_4yr \
    --output-dir "$OUT_PERSIST" &
PID_G1=$!

wait $PID_G0
wait $PID_G1

# Step 2: 7-Day (28-step) 2018 Rollout Evaluation for 6L models vs Backbone
echo "=== [Step 2/2] 7-Day (168h) 2018 Rollout Evaluation (6L Fixed) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY ar_finetune_v1.py \
    --eval-only \
    --data-path data/CRA5 \
    --stats-dir data/stats \
    --rollout-steps 28 \
    --num-init-dates 12 \
    --models \
        "Backbone_12L:weights/backbone.ckpt" \
        "6L_KD_1Step:weights/pruned_6_layer_kd_epoch_20.ckpt" \
        "6L_KD_AR:$OUT_PERSIST/pruned_6L_kd_4yr_ar_final.ckpt" \
        "6L_FT_1Step:weights/pruned_6_layer_epoch_20.ckpt" \
        "6L_FT_AR:$OUT_PERSIST/pruned_6L_ft_4yr_ar_final.ckpt" \
    --output-dir "$OUT_PERSIST/eval_v1_6l_fixed"

echo "Dual-A100 FCNv1 6L AR-2Step Job $SLURM_JOB_ID completed at $(date)"
