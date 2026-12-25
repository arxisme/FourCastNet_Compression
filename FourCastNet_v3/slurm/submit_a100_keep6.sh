#!/bin/bash
#SBATCH --job-name=FCNv3_Keep6_A100
#SBATCH --output=a100_fcnv3_keep6_%j.out
#SBATCH --error=a100_fcnv3_keep6_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=82G

# === Dual A100-40GB Parallel Keep-6 KD (GPU 0) + FT (GPU 1) with 8-bit AdamW ===
cd "$TMPDIR" || exit 1
echo "Dual-A100 FCN3 Keep-6 Job $SLURM_JOB_ID running on $(hostname) at $(date)"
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

# Step 0a: Structural Pruning (Keep-6) + 30s Synthetic GPU Smoke Test BEFORE 2.5h Pre-decoding!
echo "=== [Step 0a] Keep-6 Pruning & Fast GPU Smoke Test (verifies A100-40GB VRAM + kernels) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY prune_v3.py \
    --input-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --out-dir weights/pruned \
    --preset keep6

CUDA_VISIBLE_DEVICES=0 $RUN_PY train_ft_kd_v3.py \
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
    --optimizer adamw8bit \
    --checkpointing-level 3 \
    --log-every 4 \
    --run-name smoke_test_keep6 \
    --output-dir ./tmp_smoke || exit 1
rm -rf ./tmp_smoke
echo "=== [Step 0a PASSED] GPU forward/backward & VRAM verified cleanly! ==="

# Step 0b: Dual-GPU Pre-decode CRA5 -> NORMALIZED 72-ch FCN3 FP16 cache
CUDA_VISIBLE_DEVICES=0 $RUN_PY predecode_cra5_v3_cache.py --data-path data/CRA5 --stats-dir weights --config weights/config.json --years 2010 2015 2017 2018 2019 --rank 0 --world-size 2 &
PID_D0=$!
CUDA_VISIBLE_DEVICES=1 $RUN_PY predecode_cra5_v3_cache.py --data-path data/CRA5 --stats-dir weights --config weights/config.json --years 2010 2015 2017 2018 2019 --rank 1 --world-size 2 &
PID_D1=$!
wait $PID_D0
wait $PID_D1

# Step 2: Parallel Keep-6 KD (GPU 0) + Keep-6 FT (GPU 1) using 8-bit AdamW + checkpointing_level=3
CUDA_VISIBLE_DEVICES=0 $RUN_PY train_ft_kd_v3.py \
    --mode kd \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --student-ckpt weights/pruned/pruned_keep6_local_alt.ckpt \
    --student-config weights/pruned/pruned_keep6_local_alt_config.json \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --epochs 10 \
    --crps-epochs 2 \
    --crps-ensemble-size 2 \
    --ar-epochs 2 \
    --batch-size 1 \
    --grad-accum 2 \
    --lr 2e-5 \
    --alpha 0.85 \
    --optimizer adamw8bit \
    --checkpointing-level 3 \
    --run-name KD_keep6_4yr_a100 \
    --output-dir ./results > "$HOME/projects/FourCastNetv3/kd_keep6_${SLURM_JOB_ID}.log" 2>&1 &
PID_KD=$!

CUDA_VISIBLE_DEVICES=1 $RUN_PY train_ft_kd_v3.py \
    --mode ft \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --teacher-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --student-ckpt weights/pruned/pruned_keep6_local_alt.ckpt \
    --student-config weights/pruned/pruned_keep6_local_alt_config.json \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --epochs 10 \
    --crps-epochs 2 \
    --crps-ensemble-size 2 \
    --ar-epochs 2 \
    --batch-size 1 \
    --grad-accum 2 \
    --lr 2e-5 \
    --optimizer adamw8bit \
    --checkpointing-level 3 \
    --run-name FT_keep6_4yr_a100 \
    --output-dir ./results > "$HOME/projects/FourCastNetv3/ft_keep6_${SLURM_JOB_ID}.log" 2>&1 &
PID_FT=$!

wait $PID_KD
wait $PID_FT

mkdir -p $HOME/projects/FourCastNetv3/results
/bin/cp -rf ./results/* $HOME/projects/FourCastNetv3/results/ 2>/dev/null || true
echo "Dual-A100 FCN3 Keep-6 Job $SLURM_JOB_ID completed at $(date)"
