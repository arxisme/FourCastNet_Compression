#!/bin/bash
#SBATCH --job-name=FCNv3_Keep6_CRPS
#SBATCH --output=h100_fcnv3_keep6_crps_%j.out
#SBATCH --error=h100_fcnv3_keep6_crps_%j.err
#SBATCH --time=2-12:00:00
#SBATCH --partition=gpu-H100
#SBATCH --qos=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

# === FourCastNet v3 Keep-6 (2G + 4L) Probabilistic Spatial+Spectral CRPS + 2-Step AR-CRPS Polish on H100 ===
cd "$TMPDIR" || exit 1
echo "H100 FCN3 Keep-6 CRPS Polish Job $SLURM_JOB_ID running on $(hostname) at $(date)"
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

cp $HOME/containers/FourCastNetv2.sif ./
export PYTHONPATH="$PWD:$HOME/projects/FourCastNetv3/vendor_pkgs:$HOME/projects/FourCastNetv3/vendor_pkgs/makani_repo:$HOME/projects/FourCastNetv2/vendor_pkgs"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_COMPILE_DISABLE=1
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"
OUT_PERSIST="$HOME/projects/FourCastNetv3/results"
mkdir -p "$OUT_PERSIST"

# Ensure pruned keep6 config exists locally in $TMPDIR
$RUN_PY prune_v3.py \
    --input-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --out-dir weights/pruned \
    --preset keep6 || exit 1

INIT_CKPT="$OUT_PERSIST/KD_keep6_4yr/KD_keep6_4yr_ar_final.ckpt"
STUDENT_CFG="weights/pruned/pruned_keep6_local_alt_config.json"

# Step 0: 30s Synthetic GPU Smoke Test for E=4 1-Step CRPS + E=2 2-Step AR-CRPS VRAM safety
echo "=== [Step 0/2] Synthetic H100 VRAM Smoke Test (E=4 CRPS + E=2 AR-CRPS) ==="
$RUN_PY train_ft_kd_v3.py \
    --mode ft \
    --backend synthetic \
    --stats-dir weights \
    --config weights/config.json \
    --student-ckpt "$INIT_CKPT" \
    --student-config "$STUDENT_CFG" \
    --epochs 0 \
    --crps-epochs 1 \
    --crps-ensemble-size 4 \
    --spectral-crps-weight 0.1 \
    --ar-epochs 1 \
    --ar-crps \
    --ar-ensemble-size 2 \
    --batch-size 1 \
    --grad-accum 1 \
    --lr 1e-5 \
    --optimizer adamw \
    --checkpointing-level 3 \
    --log-every 4 \
    --run-name smoke_crps \
    --output-dir ./tmp_smoke || exit 1
rm -rf ./tmp_smoke
echo "=== [Step 0 PASSED] E=4 CRPS + E=2 AR-CRPS fit cleanly in H100 VRAM! ==="

# Step 1: 2-Epoch 1-Step Spatial+Spectral CRPS (E=4) + 2-Epoch 2-Step AR Spatial+Spectral CRPS (E=2)
echo "=== [Step 1/2] Keep-6 CRPS Polish (2 ep 1-Step CRPS E=4 + 2 ep 2-Step AR-CRPS E=2) ==="
$RUN_PY train_ft_kd_v3.py \
    --mode ft \
    --backend cra5 \
    --no-cache \
    --data-path data/CRA5 \
    --stats-dir weights \
    --config weights/config.json \
    --student-ckpt "$INIT_CKPT" \
    --student-config "$STUDENT_CFG" \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --stride 2 \
    --epochs 0 \
    --crps-epochs 2 \
    --crps-ensemble-size 4 \
    --spectral-crps-weight 0.1 \
    --ar-epochs 2 \
    --ar-crps \
    --ar-ensemble-size 2 \
    --batch-size 1 \
    --grad-accum 2 \
    --lr 1e-5 \
    --optimizer adamw \
    --checkpointing-level 3 \
    --log-every 50 \
    --run-name Keep6_CRPS_Polish \
    --output-dir "$OUT_PERSIST" || exit 1

# Step 2: 7-Day (28-step) Probabilistic Ensemble Evaluation (8 members, 8 init dates)
echo "=== [Step 2/2] 7-Day Probabilistic Ensemble Evaluation (Before vs After CRPS Polish) ==="
$RUN_PY evaluate_and_profile_v3.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --config weights/config.json \
    --models \
        "Backbone_10L:weights/backbone_v3.tar:weights/config.json" \
        "Keep6_KD_AR:$INIT_CKPT:$STUDENT_CFG" \
        "Keep6_CRPS_1Step:$OUT_PERSIST/Keep6_CRPS_Polish/Keep6_CRPS_Polish_crps_final.ckpt:$STUDENT_CFG" \
        "Keep6_CRPS_AR2:$OUT_PERSIST/Keep6_CRPS_Polish/Keep6_CRPS_Polish_ar_final.ckpt:$STUDENT_CFG" \
    --rollout-steps 28 \
    --num-init-dates 8 \
    --ensemble-size 8 \
    --output-dir "$OUT_PERSIST/eval_keep6_crps"

echo "H100 FCN3 Keep-6 CRPS Polish Job $SLURM_JOB_ID completed at $(date)"
