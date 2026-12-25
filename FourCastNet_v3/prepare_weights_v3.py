"""
prepare_weights_v3.py
=====================
Downloads the official NVIDIA FourCastNet v3 (`nvidia/fourcastnet3`) checkpoint,
configuration, normalization stats, and static auxiliary fields (`orography.nc`,
`land_mask.nc`) from Hugging Face into `weights/`.
"""

import argparse
import os
import shutil


HF_REPO_ID = "nvidia/fourcastnet3"

FILES_TO_DOWNLOAD = [
    ("config.json", "config.json"),
    ("metadata.json", "metadata.json"),
    ("training_checkpoints/best_ckpt_mp0.tar", "backbone_v3.tar"),
    ("global_means.npy", "global_means.npy"),
    ("global_stds.npy", "global_stds.npy"),
    ("orography.nc", "orography.nc"),
    ("land_mask.nc", "land_mask.nc"),
]


def download_fcn3_assets(out_dir: str = "weights", repo_id: str = HF_REPO_ID):
    from huggingface_hub import hf_hub_download

    os.makedirs(out_dir, exist_ok=True)
    for remote_path, local_name in FILES_TO_DOWNLOAD:
        dst = os.path.join(out_dir, local_name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"[Skip] Already exists: {dst}")
            continue
        print(f"[Download] {repo_id}/{remote_path} -> {dst}")
        try:
            cached_path = hf_hub_download(repo_id=repo_id, filename=remote_path)
            shutil.copy2(cached_path, dst)
        except Exception as e:
            print(f"[Warning] Could not download {remote_path} directly: {e}")
            # Try stats/ prefix fallback if HuggingFace repo organizes stats in subdir
            if local_name in ("global_means.npy", "global_stds.npy", "orography.nc", "land_mask.nc"):
                for alt_prefix in ("stats/", "aux/", ""):
                    alt_remote = f"{alt_prefix}{local_name}"
                    if alt_remote == remote_path:
                        continue
                    try:
                        cached_path = hf_hub_download(repo_id=repo_id, filename=alt_remote)
                        shutil.copy2(cached_path, dst)
                        print(f"[Download OK] Fallback {alt_remote} -> {dst}")
                        break
                    except Exception:
                        pass

    print(f"\n[Done] FCN3 assets ready in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download FourCastNet v3 weights & auxiliary files")
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    args = parser.parse_args()
    download_fcn3_assets(out_dir=args.out_dir, repo_id=args.repo_id)
