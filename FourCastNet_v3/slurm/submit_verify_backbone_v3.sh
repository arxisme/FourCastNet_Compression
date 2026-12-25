#!/bin/bash
#SBATCH --job-name=FCNv3_Verify10L
#SBATCH --output=verify_backbone_v3_%j.out
#SBATCH --error=verify_backbone_v3_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=gpu-H100
#SBATCH --qos=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

cd "$TMPDIR" || exit 1
cp -r $HOME/projects/FourCastNetv3/*.py ./
cp -r $HOME/projects/FourCastNetv3/networks ./
cp -r $HOME/projects/FourCastNetv3/utils ./
cp -r $HOME/projects/FourCastNetv3/weights ./
mkdir -p ./data
ln -s "$HOME/projects/FourCastNetv2/data/CRA5" ./data/CRA5
cp $HOME/containers/FourCastNetv2.sif ./

export PYTHONPATH="$PWD:$HOME/projects/FourCastNetv3/vendor_pkgs:$HOME/projects/FourCastNetv3/vendor_pkgs/makani_repo:$HOME/projects/FourCastNetv2/vendor_pkgs"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_COMPILE_DISABLE=1

apptainer exec --nv --bind $TMPDIR:$TMPDIR --bind $HOME:$HOME ./FourCastNetv2.sif python3 verify_backbone_v3.py
