#!/bin/bash
#SBATCH --job-name=FCNv3_Keep6_15ep5ar
#SBATCH --output=h100_fcnv3_keep6_%j.out
#SBATCH --error=h100_fcnv3_keep6_%j.err
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu-H100
#SBATCH --qos=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

# === FourCastNet v3 Keep-6 (2G + 4L) Paired-Noise KD + CRPS/AR Polish on H100 ===
cd "$TMPDIR" || exit 1
echo "H100 FCN3 Keep-6 Job $SLURM_JOB_ID running on $(hostname) at $(date)"
df -h "$TMPDIR"
nvidia-smi

# Copy project code & weights to local NVMe $TMPDIR
cp -r $HOME/projects/FourCastNetv3/*.py ./
cp -r $HOME/projects/FourCastNetv3/networks ./
cp -r $HOME/projects/FourCastNetv3/utils ./
cp -r $HOME/projects/FourCastNetv3/weights ./
mkdir -p ./results ./data

# Reuse existing 5-year CRA5 archive from FourCastNetv2 if not duplicated in v3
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

# Ensure torch_harmonics 0.8.1 has CUDA disco_kernels compiled (takes ~2-3m once on GPU node)
if ! strings $HOME/projects/FourCastNetv3/vendor_pkgs/disco_helpers*.so 2>/dev/null | grep -qi disco_cuda; then
    echo "=== [Pre-Step] Compiling torch_harmonics 0.8.1 CUDA kernels on H100 node ==="
    rm -rf "$HOME/projects/FourCastNetv3/vendor_pkgs/torch_harmonics"* \
           "$HOME/projects/FourCastNetv3/vendor_pkgs/disco_helpers"* \
           "$HOME/projects/FourCastNetv3/vendor_pkgs/attention_helpers"*
    mkdir -p "$TMPDIR/th_build"
    tar -xzf "$HOME/projects/FourCastNetv3/th_081_slim.tar.gz" -C "$TMPDIR/th_build"
    FORCE_CUDA_EXTENSION=1 TORCH_CUDA_ARCH_LIST="8.0;9.0" apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif \
        pip3 install --no-deps --no-build-isolation --no-cache-dir --upgrade --force-reinstall \
        --target="$HOME/projects/FourCastNetv3/vendor_pkgs" "$TMPDIR/th_build/torch_harmonics-0.8.1" || exit 1
    rm -rf "$TMPDIR/th_build"
fi

# Step 0a: Keep-6 Structural Pruning + 30s Synthetic GPU Smoke Test BEFORE Pre-decoding
echo "=== [Step 0a] Keep-6 Pruning & Fast H100 GPU Smoke Test ==="
$RUN_PY prune_v3.py \
    --input-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --out-dir weights/pruned \
    --preset both || exit 1

$RUN_PY train_ft_kd_v3.py \
    --mode kd \
    --backend synthetic \
    --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --student-ckpt weights/pruned/pruned_keep6_local_alt.ckpt \
    --student-config weights/pruned/pruned_keep6_local_alt_config.json \
    --epochs 1 \
    --crps-epochs 0 \
    --ar-epochs 0 \
    --batch-size 1 \
    --grad-accum 1 \
    --lr 2e-5 \
    --optimizer adamw \
    --checkpointing-level 3 \
    --log-every 4 \
    --run-name smoke_test_keep6 \
    --output-dir ./tmp_smoke || exit 1
rm -rf ./tmp_smoke
echo "=== [Step 0a PASSED] H100 CUDA DISCO kernels + forward/backward verified! ==="

# Step 0b skipped on H100 (244 GB /scratch cannot hold 1.1 TB FP16 cache);
# using on-the-fly CRA5 decoding (--no-cache) with 0 GB /scratch bloat and immediate training start!
OUT_PERSIST="$HOME/projects/FourCastNetv3/results"
mkdir -p "$OUT_PERSIST"

# Step 1: RSA Layer Similarity + Hardware Profile (Backbone 10L vs Keep-6 vs Keep-4)
echo "=== [Step 1/3] RSA Analysis & Hardware Profile ==="
$RUN_PY find_redundant_v3.py \
    --ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --output-dir "$OUT_PERSIST/rsa_v3"

$RUN_PY evaluate_and_profile_v3.py \
    --profile-only \
    --config weights/config.json \
    --stats-dir weights \
    --models \
        "Backbone_10L:weights/backbone_v3.tar:weights/config.json" \
        "Pruned_Keep6_6L:weights/pruned/pruned_keep6_local_alt.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
        "Pruned_Keep4_4L:weights/pruned/pruned_keep4_local_alt.ckpt:weights/pruned/pruned_keep4_local_alt_config.json" \
    --output-dir "$OUT_PERSIST/profile_v3"

# Step 2: 4-Year Paired-Noise KD (stride=2 -> 2,920 pairs/epoch, 15 epochs KD + 5 epochs AR-2Step)
echo "=== [Step 2/3] Keep-6 Paired-Noise KD (15 ep) + AR-2Step (5 ep) ==="
$RUN_PY train_ft_kd_v3.py \
    --mode kd \
    --backend cra5 \
    --no-cache \
    --data-path data/CRA5 \
    --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --student-ckpt weights/pruned/pruned_keep6_local_alt.ckpt \
    --student-config weights/pruned/pruned_keep6_local_alt_config.json \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --stride 2 \
    --epochs 15 \
    --crps-epochs 0 \
    --ar-epochs 5 \
    --batch-size 1 \
    --grad-accum 2 \
    --lr 2e-5 \
    --alpha 0.85 \
    --optimizer adamw \
    --checkpointing-level 3 \
    --log-every 50 \
    --run-name KD_keep6_4yr \
    --output-dir "$OUT_PERSIST"

# Step 3: 7-Day (28-step) Probabilistic Ensemble Evaluation (8 members, 8 init dates)
echo "=== [Step 3/3] 7-Day Probabilistic Ensemble Evaluation ==="
$RUN_PY evaluate_and_profile_v3.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --config weights/config.json \
    --models \
        "Backbone_10L:weights/backbone_v3.tar:weights/config.json" \
        "Keep6_Raw:weights/pruned/pruned_keep6_local_alt.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
        "Keep6_KD_Best:$OUT_PERSIST/KD_keep6_4yr/KD_keep6_4yr_best.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
        "Keep6_KD_AR:$OUT_PERSIST/KD_keep6_4yr/KD_keep6_4yr_ar_final.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
    --rollout-steps 28 \
    --num-init-dates 8 \
    --ensemble-size 8 \
    --output-dir "$OUT_PERSIST/eval_keep6_full"

echo "H100 FCN3 Keep-6 Job $SLURM_JOB_ID completed at $(date)"
