#!/bin/bash
#SBATCH --job-name=FCNv2_5L_Full
#SBATCH --output=a100_5l_%j.out
#SBATCH --error=a100_5l_%j.err
#SBATCH --time=72:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=82G

# === Full 4-Year (12 mo/yr) 5-Layer Pruned [2, 4, 6, 8, 9] (50% prunable blocks) KD+AR + Unified Paper Eval ===
cd "$TMPDIR" || exit 1
echo "A100 Full-4yr 5L-Mid Job $SLURM_JOB_ID running on $(hostname) at $(date)"
df -h "$TMPDIR"
nvidia-smi

cp -r $HOME/projects/FourCastNetv2/*.py ./
cp -r $HOME/projects/FourCastNetv2/networks ./
cp -r $HOME/projects/FourCastNetv2/utils ./
cp -r $HOME/projects/FourCastNetv2/vendor_pkgs ./
cp -r $HOME/projects/FourCastNetv2/weights ./
cp -r $HOME/projects/FourCastNetv2/data ./
mkdir -p ./results
cp -rf $HOME/projects/FourCastNetv2/results/KD_pruned_3_layer_mid_kd_4yr ./results/ 2>/dev/null || true
cp -rf $HOME/projects/FourCastNetv2/results/KD_pruned_5_layer_mid_kd_4yr ./results/ 2>/dev/null || true
cp $HOME/containers/FourCastNetv2.sif ./

export PYTHONPATH="$PWD:$PWD/vendor_pkgs"
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"

# Step 0: Dual-GPU Pre-decode all 7,300 6-hourly CRA5 .bin files (~1.1 TB into 2.1 TB /scratch)
echo "=== [Step 0/3] Dual-GPU Pre-decoding Full 5-Year CRA5 (7,300 files) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY predecode_cra5_cache.py --data-path data/CRA5 --years 2010 2015 2017 2018 2019 --rank 0 --world-size 2 &
PID_D0=$!
CUDA_VISIBLE_DEVICES=1 $RUN_PY predecode_cra5_cache.py --data-path data/CRA5 --years 2010 2015 2017 2018 2019 --rank 1 --world-size 2 &
PID_D1=$!
wait $PID_D0
wait $PID_D1
df -h "$TMPDIR"

# Step 1: Generate pruned_5_layer_mid.ckpt ([2, 4, 6, 8, 9] -> depth 7) and pruned_3_layer_mid.ckpt ([3, 5, 7] -> depth 9)
echo "=== [Step 1/3] Structural Layer Pruning ([3,5,7] & [2,4,6,8,9]) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY prune_v2.py --input-ckpt weights/backbone_v2.ckpt --config weights/config.json --out-dir weights/pruned

# Step 2: Full 4-Year KD-only (100% /scratch I/O bandwidth!) for 5-Layer Pruned [2, 4, 6, 8, 9]
echo "=== [Step 2/3] Full 4-Year KD+AR for Pruned 5-Layer [2, 4, 6, 8, 9] (20 Ep Cosine + 5 Ep AR-2Step) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY train_ft_kd_v2.py \
    --mode kd \
    --backend cra5 \
    --data-path data/CRA5 \
    --val-data-path data/CRA5 \
    --teacher-ckpt weights/backbone_v2.ckpt \
    --config weights/config.json \
    --student-ckpts weights/pruned/pruned_5_layer_mid.ckpt \
    --train-years 2010 2015 2017 2019 \
    --val-year 2018 \
    --epochs 20 \
    --ar-epochs 5 \
    --lr 1e-4 \
    --scheduler cosine \
    --batch-size 1 \
    --alpha 0.85 \
    --output-dir ./results > "$HOME/projects/FourCastNetv2/kd_5l_full_${SLURM_JOB_ID}.log" 2>&1

# Step 3: Unified Paper Evaluation (Backbone + Raw Pruned Baselines + Full-4yr 3L-Mid KD+AR + Full-4yr 5L-Mid KD+AR)
# Uses saved 2D per-gridpoint climatology map (data/stats/time_means_eval.npy) for meteorological ACC
echo "=== [Step 3/3] Unified 7-Day Full-Year 2018 Rollout & Hardware Profile (with 2D Climatology ACC) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY evaluate_and_profile_v2.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir data/stats \
    --config weights/config.json \
    --models \
        "Backbone:weights/backbone_v2.ckpt" \
        "Pruned_3L_Mid_Raw:weights/pruned/pruned_3_layer_mid.ckpt" \
        "Pruned_3L_Mid_KD_AR:./results/KD_pruned_3_layer_mid_kd_4yr/pruned_3_layer_mid_kd_4yr_best.ckpt" \
        "Pruned_5L_Mid_Raw:weights/pruned/pruned_5_layer_mid.ckpt" \
        "Pruned_5L_Mid_KD_AR:./results/KD_pruned_5_layer_mid_kd_4yr/pruned_5_layer_mid_kd_4yr_best.ckpt" \
    --rollout-steps 28 \
    --num-init-dates 12 \
    --output-dir ./results/precision_study_final_paper

mkdir -p $HOME/projects/FourCastNetv2/results
/bin/cp -rf ./results/KD_pruned_5_layer_mid_kd_4yr $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
/bin/cp -rf ./results/precision_study_final_paper $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
echo "A100 Full-4yr 5L-Mid Job $SLURM_JOB_ID completed at $(date)"
