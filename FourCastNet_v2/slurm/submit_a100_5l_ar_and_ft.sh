#!/bin/bash
#SBATCH --job-name=FCNv2_5L_AR_FT
#SBATCH --output=a100_5l_ar_ft_%j.out
#SBATCH --error=a100_5l_ar_ft_%j.err
#SBATCH --time=72:00:00
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=82G

# === 5L-Mid [2,4,6,8,9] Phase-2 KD AR (Ep 21-25) + Full 4-Year 5L-Mid FT+AR (Ep 1-25) ===
cd "$TMPDIR" || exit 1
echo "Job $SLURM_JOB_ID running on $(hostname) at $(date)"
df -h "$TMPDIR"

cp -r $HOME/projects/FourCastNetv2/*.py ./
cp -r $HOME/projects/FourCastNetv2/networks ./
cp -r $HOME/projects/FourCastNetv2/utils ./
cp -r $HOME/projects/FourCastNetv2/vendor_pkgs ./
cp -r $HOME/projects/FourCastNetv2/weights ./
cp -r $HOME/projects/FourCastNetv2/data ./
mkdir -p ./results
cp -rf $HOME/projects/FourCastNetv2/results/KD_pruned_5_layer_mid_kd_4yr ./results/ 2>/dev/null || true
cp -rf $HOME/projects/FourCastNetv2/results/FT_pruned_5_layer_mid_ft_4yr ./results/ 2>/dev/null || true
cp $HOME/containers/FourCastNetv2.sif ./

export PYTHONPATH="$PWD:$PWD/vendor_pkgs"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"

echo "=== [Step 0/4] Dual-GPU Pre-decoding CRA5 (7,300 files) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY predecode_cra5_cache.py --data-path data/CRA5 --years 2010 2015 2017 2018 2019 --rank 0 --world-size 2 &
PID_D0=$!
CUDA_VISIBLE_DEVICES=1 $RUN_PY predecode_cra5_cache.py --data-path data/CRA5 --years 2010 2015 2017 2018 2019 --rank 1 --world-size 2 &
PID_D1=$!
wait $PID_D0
wait $PID_D1

echo "=== [Step 1/4] Generating pruned checkpoints ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY prune_v2.py --input-ckpt weights/backbone_v2.ckpt --config weights/config.json --out-dir weights/pruned

echo "=== [Step 2/4] Resuming 5L-Mid KD Phase-2 AR-2Step (Epochs 21 -> 25) ==="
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
    --output-dir ./results > "$HOME/projects/FourCastNetv2/kd_5l_ar_${SLURM_JOB_ID}.log" 2>&1

echo "=== [Step 3/4] Full 4-Year 5L-Mid FT + AR-2Step (Epochs 1 -> 25) ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY train_ft_kd_v2.py \
    --mode ft \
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
    --output-dir ./results > "$HOME/projects/FourCastNetv2/ft_5l_full_${SLURM_JOB_ID}.log" 2>&1

echo "=== [Step 4/4] Evaluating 5L-Mid KD+AR & FT+AR with 2D Climatology ACC ==="
CUDA_VISIBLE_DEVICES=0 $RUN_PY evaluate_and_profile_v2.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir data/stats \
    --config weights/config.json \
    --models \
        "Backbone:weights/backbone_v2.ckpt" \
        "Pruned_5L_Mid_KD_AR:./results/KD_pruned_5_layer_mid_kd_4yr/pruned_5_layer_mid_kd_4yr_best.ckpt" \
        "Pruned_5L_Mid_FT_AR:./results/FT_pruned_5_layer_mid_ft_4yr/pruned_5_layer_mid_ft_4yr_best.ckpt" \
    --rollout-steps 28 \
    --num-init-dates 12 \
    --output-dir ./results/precision_study_5l_kd_vs_ft

mkdir -p $HOME/projects/FourCastNetv2/results
/bin/cp -rf ./results/KD_pruned_5_layer_mid_kd_4yr $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
/bin/cp -rf ./results/FT_pruned_5_layer_mid_ft_4yr $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
/bin/cp -rf ./results/precision_study_5l_kd_vs_ft $HOME/projects/FourCastNetv2/results/ 2>/dev/null || true
echo "Job $SLURM_JOB_ID completed at $(date)"
