#!/bin/bash
#SBATCH --job-name=FCNv3_EvalUnified
#SBATCH --output=h100_fcnv3_eval_unified_%j.out
#SBATCH --error=h100_fcnv3_eval_unified_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=gpu-H100
#SBATCH --qos=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

cd "$TMPDIR" || exit 1
echo "H100 FCN3 Unified 5-Model Eval Job $SLURM_JOB_ID running on $(hostname) at $(date)"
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

# Recreate pruned keep6 & keep4 configs/raw checkpoints locally in $TMPDIR
$RUN_PY prune_v3.py \
    --input-ckpt weights/backbone_v3.tar \
    --config weights/config.json \
    --out-dir weights/pruned \
    --preset both || exit 1

$RUN_PY evaluate_and_profile_v3.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir weights \
    --config weights/config.json \
    --clim-path weights/time_means_eval.npy \
    --models \
        "Backbone_10L:weights/backbone_v3.tar:weights/config.json" \
        "Keep6_CRPS_AR2:$OUT_PERSIST/Keep6_CRPS_Polish/Keep6_CRPS_Polish_ar_final.ckpt:weights/pruned/pruned_keep6_local_alt_config.json" \
        "Keep4_Raw:weights/pruned/pruned_keep4_local_alt.ckpt:weights/pruned/pruned_keep4_local_alt_config.json" \
        "Keep4_KD_Best:$OUT_PERSIST/KD_keep4_4yr/KD_keep4_4yr_best.ckpt:weights/pruned/pruned_keep4_local_alt_config.json" \
        "Keep4_Joint_AR:$OUT_PERSIST/KD_keep4_4yr/KD_keep4_4yr_ar_final.ckpt:weights/pruned/pruned_keep4_local_alt_config.json" \
    --rollout-steps 28 \
    --num-init-dates 8 \
    --ensemble-size 8 \
    --output-dir "$OUT_PERSIST/eval_keep4_unified"

echo "H100 FCN3 Unified Eval Job $SLURM_JOB_ID completed at $(date)"
