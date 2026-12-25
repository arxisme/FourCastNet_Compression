#!/bin/bash
#SBATCH --job-name=FCNv2_Fix2
#SBATCH --output=h100_fix2_%j.out
#SBATCH --error=h100_fix2_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu-H100
#SBATCH --qos=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G

cd "$TMPDIR" || exit 1
echo "Fix-2 (2D Climatology ACC) Job $SLURM_JOB_ID running on $(hostname) at $(date)"

cp -r $HOME/projects/FourCastNetv2/*.py ./
cp -r $HOME/projects/FourCastNetv2/networks ./
cp -r $HOME/projects/FourCastNetv2/utils ./
cp -r $HOME/projects/FourCastNetv2/vendor_pkgs ./
cp -r $HOME/projects/FourCastNetv2/weights ./
cp -r $HOME/projects/FourCastNetv2/data ./
mkdir -p ./results
cp -rf $HOME/projects/FourCastNetv2/results/KD_pruned_3_layer_mid_kd_4yr ./results/
cp $HOME/containers/FourCastNetv2.sif ./

export PYTHONPATH="$PWD:$PWD/vendor_pkgs"
RUN_PY="apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3"

# Compute 2D per-gridpoint climatology (time_means_eval.npy) across 2010,2015,2017,2019 (stride=8 -> 730 states)
# and re-evaluate Backbone + Full-Year 3L-Mid [3,5,7] KD+AR on full-year 2018 with proper 2D ACC
$RUN_PY evaluate_and_profile_v2.py \
    --backend cra5 \
    --data-path data/CRA5 \
    --stats-dir data/stats \
    --config weights/config.json \
    --clim-years 2010 2015 2017 2019 \
    --clim-stride 8 \
    --models \
        "Backbone:weights/backbone_v2.ckpt" \
        "Pruned_3L_Mid_KD_AR:./results/KD_pruned_3_layer_mid_kd_4yr/pruned_3_layer_mid_kd_4yr_best.ckpt" \
    --rollout-steps 28 \
    --num-init-dates 12 \
    --output-dir ./results/precision_study_3l_mid_full_acc2d

# Save 2D climatology map permanently to $HOME/projects/FourCastNetv2/data/stats/
cp -f data/stats/time_means_eval.npy $HOME/projects/FourCastNetv2/data/stats/time_means_eval.npy
mkdir -p $HOME/projects/FourCastNetv2/results
/bin/cp -rf ./results/precision_study_3l_mid_full_acc2d $HOME/projects/FourCastNetv2/results/
echo "Fix-2 Job $SLURM_JOB_ID completed at $(date)"
