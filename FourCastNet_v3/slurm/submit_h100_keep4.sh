#!/bin/bash
#SBATCH --job-name=FCNv3_Keep4_Joint
#SBATCH --output=h100_fcnv3_keep4_%j.out
#SBATCH --error=h100_fcnv3_keep4_%j.err
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu-H100
#SBATCH --qos=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

# === FourCastNet v3 Keep-4 (2G + 2L, 2.31x Speedup) Paired-Noise KD + Joint AR [CRPS + Teacher MSE] on H100 ===
cd "$TMPDIR" || exit 1
echo "H100 FCN3 Keep-4 Joint KD+AR-CRPS Job $SLURM_JOB_ID running on $(hostname) at $(date)"
df -h "$TMPDIR"
nvidia-smi

cp -r $HOME/projects/FourCastNetv3/*.py ./
cp -r $HOME/projects/FourCastNetv3/networks ./
cp -r $HOME/projects/FourCastNetv3/utils ./
cp -r $HOME/projects/FourCastNetv3/weights ./
mkdir -p ./results ./data

if [ -d "$HOME/projects/FourCastNetv3/data/CRA5" ]; then
    ln -s "$HOME/projects/FourCastNetv3/data/CRA5" ./data/CRA5
elif [ -d "$HOME/projects/FourCastNetv2/data/CRA5" ]; then
    ln -s "$HOME/projects/FourCastNetv2/data/CRA5" ./data/CRA5
fi

if [ -f "$HOME/projects/FourCastNetv2/data/stats/time_means_eval.npy" ]; then
    cp "$HOME/projects/FourCastNetv2/data/stats/time_means_eval.npy" ./weights/time_means_eval.npy
fi

cp $HOME/containers/FourCastNetv2.sif ./
export PYTHONPATH="$PWD:$HOME/projects/FourCastNetv3/vendor_pkgs:$HOME/projects/FourCastNetv3/vendor_pkgs/makani_repo:$HOME/projects/FourCastNetv2/vendor_pkgs"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_COMPILE_DISABLE=1
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"
OUT_PERSIST="$HOME/projects/FourCastNetv3/results"
mkdir -p "$OUT_PERSIST"

# Step 0a: Structural Keep-4 Pruning (drops 6 of 8 Local DISCO blocks: [2, 3, 4, 7, 8, 9]; protects Global [0, 5])
echo "=== [Step 0a] Keep-4 Pruning (10L -> 4L: 2G + 2L) ==="
$RUN_PY prune_v3.py \
    --input-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --out-dir weights/pruned \
    --preset both || exit 1

STUDENT_CKPT="weights/pruned/pruned_keep4_local_alt.ckpt"
STUDENT_CFG="weights/pruned/pruned_keep4_local_alt_config.json"

# Step 0b: Synthetic H100 VRAM Smoke Test for BOTH Stage 1 (KD) AND Stage 2 (Joint AR [CRPS + Teacher MSE], E=2)
echo "=== [Step 0b] H100 VRAM Smoke Test (Stage 1 KD + Stage 2 Joint AR-CRPS + Teacher MSE) ==="
$RUN_PY train_ft_kd_v3.py \
    --mode kd \
    --backend synthetic \
    --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --student-ckpt "$STUDENT_CKPT" \
    --student-config "$STUDENT_CFG" \
    --epochs 1 \
    --crps-epochs 0 \
    --ar-epochs 1 \
    --ar-crps \
    --ar-ensemble-size 2 \
    --ar-kd-weight 1.0 \
    --spectral-crps-weight 0.1 \
    --batch-size 1 \
    --grad-accum 1 \
    --lr 2e-5 \
    --optimizer adamw \
    --checkpointing-level 3 \
    --save-best-only \
    --log-every 4 \
    --run-name smoke_keep4 \
    --output-dir ./tmp_smoke || exit 1
rm -rf ./tmp_smoke
echo "=== [Step 0b PASSED] Stage 1 KD + Stage 2 Joint AR-CRPS+KD fit cleanly in H100 VRAM! ==="

# Step 1: 4-Year Paired-Noise KD (12 epochs, E=1) + Joint 2-Step AR [Spatial+Spectral CRPS + Teacher MSE] (4 epochs, E=2)
echo "=== [Step 1/2] Keep-4 Paired-Noise KD (12 ep) + Joint 2-Step AR [CRPS + Teacher MSE] (4 ep, E=2) ==="
$RUN_PY train_ft_kd_v3.py \
    --mode kd \
    --backend cra5 \
    --no-cache \
    --data-path data/CRA5 \
    --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --student-ckpt "$STUDENT_CKPT" \
    --student-config "$STUDENT_CFG" \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --stride 2 \
    --epochs 12 \
    --crps-epochs 0 \
    --ar-epochs 4 \
    --ar-crps \
    --ar-ensemble-size 2 \
    --ar-kd-weight 1.0 \
    --spectral-crps-weight 0.1 \
    --batch-size 1 \
    --grad-accum 2 \
    --lr 2e-5 \
    --alpha 0.85 \
    --optimizer adamw \
    --checkpointing-level 3 \
    --save-best-only \
    --log-every 50 \
    --run-name KD_keep4_4yr \
    --output-dir "$OUT_PERSIST" || exit 1

# Step 2: Unified 7-Day Probabilistic Ensemble Evaluation WITH 2D-Climatology ACC across Backbone_10L + Keep-6 + Keep-4
echo "=== [Step 2/2] Unified 7-Day Probabilistic Ensemble Evaluation (RMSE, ACC, CRPS, SSR) ==="
$RUN_PY evaluate_and_profile_v3.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --config weights/config.json \
    --clim-path weights/time_means_eval.npy \
    --models \
        "Backbone_10L:weights/backbone_v3.tar:weights/config.json" \
        "Keep6_CRPS_AR2:$OUT_PERSIST/Keep6_CRPS_Polish/Keep6_CRPS_Polish_ar_final.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
        "Keep4_Raw:$STUDENT_CKPT:$STUDENT_CFG" \
        "Keep4_KD_Best:$OUT_PERSIST/KD_keep4_4yr/KD_keep4_4yr_best.ckpt:$STUDENT_CFG" \
        "Keep4_Joint_AR:$OUT_PERSIST/KD_keep4_4yr/KD_keep4_4yr_ar_final.ckpt:$STUDENT_CFG" \
    --rollout-steps 28 \
    --num-init-dates 8 \
    --ensemble-size 8 \
    --output-dir "$OUT_PERSIST/eval_keep4_unified"

echo "H100 FCN3 Keep-4 Joint KD+AR-CRPS Job $SLURM_JOB_ID completed at $(date)"
