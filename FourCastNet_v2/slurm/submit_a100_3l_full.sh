#!/bin/bash
#SBATCH --job-name=FCNv2_3L_Full
#SBATCH --output=a100_3l_%j.out
#SBATCH --error=a100_3l_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=82G

# === Full 4-Year (12 months/yr) 3-Layer Pruned [3, 5, 7] KD + FT on Dual A100-40GB ===
cd "$TMPDIR" || exit 1
echo "Dual-A100 Full-4yr 3L-Mid Job $SLURM_JOB_ID running on $(hostname) at $(date)"
echo "TMPDIR: $TMPDIR"
df -h "$TMPDIR"
nvidia-smi

# Copy project code, vendor packages, weights, and full 12-month CRA5 data to /scratch (2.1 TB)
cp -r $HOME/projects/FourCastNetv2/*.py ./
cp -r $HOME/projects/FourCastNetv2/*.sh ./
cp -r $HOME/projects/FourCastNetv2/networks ./
cp -r $HOME/projects/FourCastNetv2/utils ./
cp -r $HOME/projects/FourCastNetv2/vendor_pkgs ./
cp -r $HOME/projects/FourCastNetv2/weights ./
cp -r $HOME/projects/FourCastNetv2/data ./
mkdir -p ./results
cp $HOME/containers/FourCastNetv2.sif ./

export PYTHONPATH="$PWD:$PWD/vendor_pkgs"
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"

# Step 0: Dual-GPU Pre-decode all 7,300 6-hourly CRA5 .bin files into $TMPDIR/cra5_fp16_cache (~1.1 TB)
echo "=== [Step 0/3] Dual-GPU Pre-decoding Full 5-Year CRA5 (7,300 files) to $TMPDIR/cra5_fp16_cache ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY predecode_cra5_cache.py --data-path data/CRA5 --years 2010 2015 2017 2018 2019 --rank 0 --world-size 2 &
PID_D0=$!
CUDA_VISIBLE_DEVICES=1 $RUN_PY predecode_cra5_cache.py --data-path data/CRA5 --years 2010 2015 2017 2018 2019 --rank 1 --world-size 2 &
PID_D1=$!
wait $PID_D0
wait $PID_D1
df -h "$TMPDIR"

# Step 1: Generate pruned_3_layer_mid.ckpt (deleting middle high-RSA blocks [3, 5, 7])
echo "=== [Step 1/3] Structural Layer Pruning ([3, 5, 7]) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY prune_v2.py --input-ckpt weights/backbone_v2.ckpt --config weights/config.json --out-dir weights/pruned

# Step 2: Full 4-Year Training in parallel: KD (GPU 0) + FT (GPU 1) for [3, 5, 7]
echo "=== [Step 2/3] Launching Parallel Full 4-Year Training: KD (GPU 0) + FT (GPU 1) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY train_ft_kd_v2.py \
    --mode kd \
    --backend cra5 \
    --data-path data/CRA5 \
    --val-data-path data/CRA5 \
    --teacher-ckpt weights/backbone_v2.ckpt \
    --config weights/config.json \
    --student-ckpts weights/pruned/pruned_3_layer_mid.ckpt \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --epochs 20 \
    --ar-epochs 5 \
    --lr 1e-4 \
    --scheduler cosine \
    --batch-size 1 \
    --alpha 0.85 \
    --output-dir ./results > "$HOME/projects/FourCastNetv2/kd_3l_full_${SLURM_JOB_ID}.log" 2>&1 &
PID_KD=$!

CUDA_VISIBLE_DEVICES=1 $RUN_PY train_ft_kd_v2.py \
    --mode ft \
    --backend cra5 \
    --data-path data/CRA5 \
    --val-data-path data/CRA5 \
    --teacher-ckpt weights/backbone_v2.ckpt \
    --config weights/config.json \
    --student-ckpts weights/pruned/pruned_3_layer_mid.ckpt \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --epochs 20 \
    --ar-epochs 5 \
    --lr 1e-4 \
    --scheduler cosine \
    --batch-size 1 \
    --output-dir ./results > "$HOME/projects/FourCastNetv2/ft_3l_full_${SLURM_JOB_ID}.log" 2>&1 &
PID_FT=$!

echo "Parallel PIDs started: KD=$PID_KD (GPU 0), FT=$PID_FT (GPU 1). Waiting for both..."
wait $PID_KD
RC_KD=$?
wait $PID_FT
RC_FT=$?
echo "Training finished: RC_KD=$RC_KD, RC_FT=$RC_FT"

# Step 3: 7-Day (28-step = 168h) Full-Year 2018 Rollout Evaluation & Hardware Profiling
echo "=== [Step 3/3] 7-Day Rollout Evaluation & Hardware Profiling ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY evaluate_and_profile_v2.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --config weights/config.json \
    --models \
        "Backbone:weights/backbone_v2.ckpt" \
        "Pruned_3L_Mid_KD_Best:./results/KD_pruned_3_layer_mid_kd_4yr/pruned_3_layer_mid_kd_4yr_best.ckpt" \
        "Pruned_3L_Mid_KD_AR:./results/KD_pruned_3_layer_mid_kd_4yr/pruned_3_layer_mid_kd_4yr_ar_final.ckpt" \
        "Pruned_3L_Mid_FT_Best:./results/FT_pruned_3_layer_mid_ft_4yr/pruned_3_layer_mid_ft_4yr_best.ckpt" \
        "Pruned_3L_Mid_FT_AR:./results/FT_pruned_3_layer_mid_ft_4yr/pruned_3_layer_mid_ft_4yr_ar_final.ckpt" \
    --rollout-steps 28 \
    --num-init-dates 12 \
    --output-dir ./results/precision_study_3l_mid_full

mkdir -p $HOME/projects/FourCastNetv2/results
/bin/cp -rf ./results/KD_pruned_3_layer_mid_kd_4yr $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
/bin/cp -rf ./results/FT_pruned_3_layer_mid_ft_4yr $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
/bin/cp -rf ./results/precision_study_3l_mid_full $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
echo "Dual-A100 Full-4yr 3L-Mid Job $SLURM_JOB_ID completed at $(date)"
