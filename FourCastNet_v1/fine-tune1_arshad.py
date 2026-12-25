import os
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from networks.afnonet import AFNONet
import h5py
import numpy as np
from collections import OrderedDict
from evaluate import run_full_year_benchmark


def latitude_weighted_mse(pred, target):
    """
    Calculates MSE weighted by the cosine of the latitude.
    pred/target shape: [Batch, Channels, Lat, Lon]
    """
    # Create latitude weights: cos(lat)
    # 720 points from 90N to 90S
    lats = torch.linspace(90, -90, 720).to(pred.device)
    weights = torch.cos(torch.deg2rad(lats)).view(1, 1, 720, 1)
    
    # Standard MSE multiplied by weights
    loss = (pred - target) ** 2
    weighted_loss = (loss * weights).mean()
    return weighted_loss



class ERA5MultiYearDataset(Dataset):
    def __init__(self, file_paths, stats_root="data/stats"):
        self.file_paths = file_paths

        means_arr = np.load(os.path.join(stats_root, "global_means.npy"))
        stds_arr = np.load(os.path.join(stats_root, "global_stds.npy"))

        # Extract per-channel scalars and reshape to (C,1,1) for broadcasting
        if means_arr.ndim >= 2:
            ch_means = means_arr[0, :20]
        else:
            ch_means = means_arr[:20]
        if stds_arr.ndim >= 2:
            ch_stds = stds_arr[0, :20]
        else:
            ch_stds = stds_arr[:20]

        self.means = ch_means.reshape(20, 1, 1).astype(np.float32)
        self.stds = ch_stds.reshape(20, 1, 1).astype(np.float32)

        self.file_lengths = []
        self.cumulative_lengths = [0]

        for path in self.file_paths:
            with h5py.File(path, 'r') as f:
                length = f['fields'].shape[0] - 1
                self.file_lengths.append(length)
                self.cumulative_lengths.append(self.cumulative_lengths[-1] + length)

    def __len__(self):
        return int(self.cumulative_lengths[-1])

    def __getitem__(self, idx):
        file_idx = 0
        for i in range(len(self.cumulative_lengths) - 1):
            if idx < self.cumulative_lengths[i + 1]:
                file_idx = i
                break

        local_idx = int(idx - self.cumulative_lengths[file_idx])
        with h5py.File(self.file_paths[file_idx], 'r', swmr=True) as f:
            x = f['fields'][local_idx, :20, :720, :].astype(np.float32)
            y = f['fields'][local_idx + 1, :20, :720, :].astype(np.float32)

        # Normalize: means/stds are (C,1,1), x,y are (C,H,W)
        x = (x - self.means) / self.stds
        y = (y - self.means) / self.stds

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()

def fine_tune_model(params_obj, pruned_ckpt_path, train_file_list, epochs, model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize Model with Pruned Depth
    model = AFNONet(params_obj).to(device)
    
    # 2. Load the Pruned Weights
    checkpoint = torch.load(pruned_ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state', checkpoint)
    # model.load_state_dict(state_dict, strict=True)
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    
    # Load into the model
    model.load_state_dict(new_state_dict, strict=False)
    
    # 3. Training Setup
    optimizer = optim.Adam(model.parameters(), lr=1e-4)  # Small LR for recovery
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=10,
        gamma=0.1,
    )

    dataset = ERA5MultiYearDataset(train_file_list)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=4, pin_memory=True)

    model.train()
    print("Starting Fine-Tuning...")

    for epoch in range(epochs):
        epoch_loss = 0
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device).float(), y.to(device).float()
            
            optimizer.zero_grad()
            prediction = model(x)
            
            # Loss calculation
            loss = latitude_weighted_mse(prediction, y)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i}/{len(loader)}], Loss: {loss.item():.6f}")
        scheduler.step()

        # Save checkpoint after each epoch
        print(f'Running epoch {epoch+1}...')
        out_dir = os.path.join("weights", "arshad", "fine-tuned_two_years", model_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{model_name}_epoch_{epoch+1}.ckpt")
        torch.save({'model_state': model.state_dict()}, out_path)
        try:
            run_full_year_benchmark(params_obj, out_path, "data/out_of_sample/2018.h5", num_steps=1)
        except Exception as e:
            print(f"Benchmarking failed: {e}")

if __name__ == "__main__":
    # Base parameters
    params = {
        'patch_size': 8,
        'embed_dim': 768,
        'num_blocks': 8,
        'in_channels': 20,
        'out_channels': 20,
        'img_size': (720, 1440),
    }
    class ParamsObject:
        def __init__(self, **entries):
            self.__dict__.update(entries)
            # Match internal naming used in afnonet.py
            self.in_channels = entries.get('in_channels', entries.get('N_in_channels'))
            self.out_channels = entries.get('out_channels', entries.get('N_out_channels'))
            self.patch_size = entries.get('patch_size')
            self.num_blocks = entries.get('num_blocks')
            self.embed_dim = entries.get('embed_dim')
            self.depth = entries.get('depth')
            self.img_size = entries.get('img_size')

    # Create list of paths for 2014 and 2015
    training_files = [
        "../../../Dataset-downloader-converter/physicsnemo/examples/weather/dataset_download/arshad_version/hdf5_data/train/2017.h5",
        "../../../Dataset-downloader-converter/physicsnemo/examples/weather/dataset_download/arshad_version/hdf5_data/train/2015.h5"
    ]

    models_to_finetune = [
        {"name": "original", "depth": 12, "ckpt": "weights/backbone.ckpt"},
        {"name": "pruned_1_layer", "depth": 11, "ckpt": "weights/arshad/pruned_1_layer.ckpt"},
        {"name": "pruned_2_layer", "depth": 10, "ckpt": "weights/arshad/pruned_2_layer.ckpt"},
        {"name": "pruned_3_layer", "depth": 9, "ckpt": "weights/arshad/pruned_3_layer.ckpt"},
        {"name": "pruned_4_layer", "depth": 8, "ckpt": "weights/arshad/pruned_4_layer.ckpt"},
        {"name": "pruned_5_layer", "depth": 7, "ckpt": "weights/arshad/pruned_5_layer.ckpt"},
        {"name": "pruned_6_layer", "depth": 6, "ckpt": "weights/arshad/pruned_6_layer.ckpt"},
    ]

    epochs = 6
    for model_info in models_to_finetune:
        print(f"\n{'='*50}\nStarting fine-tuning for {model_info['name']} (Depth: {model_info['depth']})\n{'='*50}")
        # Copy base params and set the specific depth
        current_params = params.copy()
        current_params['depth'] = model_info['depth']
        params_obj = ParamsObject(**current_params)
        
        fine_tune_model(params_obj, model_info['ckpt'], training_files, epochs, model_info['name'])