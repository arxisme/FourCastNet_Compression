# ==============================================================================
# Knowledge Distillation for FourCastNet
# ==============================================================================
# This script fine-tunes a pruned "Student" model by making it mimic the 
# predictions of the original, fully-trained "Teacher" backbone model.
# ==============================================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import h5py
from collections import OrderedDict
from networks.afnonet import AFNONet
from evaluate import run_full_year_benchmark

# ------------------------------------------------------------------------------
# STEP 1: Loss Function Definitions
# ------------------------------------------------------------------------------
def latitude_weighted_mse(pred, target):
    """
    Standard loss: Compares a prediction against the ground truth (or teacher),
    weighting the errors by the cosine of the latitude so the poles don't dominate.
    """
    lats = torch.linspace(90, -90, 720).to(pred.device)
    weights = torch.cos(torch.deg2rad(lats)).view(1, 1, 720, 1)
    
    loss = (pred - target) ** 2
    weighted_loss = (loss * weights).mean()
    return weighted_loss

def knowledge_distillation_loss(student_pred, teacher_pred, true_target, alpha=0.7):
    """
    The core KD loss function.
    - student_pred: What the pruned model predicts.
    - teacher_pred: What the original backbone predicts.
    - true_target: The actual ERA5 weather data.
    """
    # Error against actual future weather
    true_loss = latitude_weighted_mse(student_pred, true_target)
    
    # Error against Teacher's prediction (the "soft targets")
    teacher_loss = latitude_weighted_mse(student_pred, teacher_pred)
    
    # Combine them
    total_loss = (alpha * teacher_loss) + ((1 - alpha) * true_loss)
    return total_loss, true_loss, teacher_loss


# ------------------------------------------------------------------------------
# STEP 2: Dataset and Dataloader
# ------------------------------------------------------------------------------
class ERA5MultiYearDataset(Dataset):
    def __init__(self, file_paths, stats_root="data/stats"):
        self.file_paths = file_paths

        means_arr = np.load(os.path.join(stats_root, "global_means.npy"))
        stds_arr = np.load(os.path.join(stats_root, "global_stds.npy"))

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

        x = (x - self.means) / self.stds
        y = (y - self.means) / self.stds

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


# ------------------------------------------------------------------------------
# STEP 3 & 4: Setup Models
# ------------------------------------------------------------------------------
def load_model(params_obj, ckpt_path, device, is_teacher=False):
    model = AFNONet(params_obj).to(device)
    
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state', checkpoint)
    
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
        
    model.load_state_dict(new_state_dict, strict=False)
    
    if is_teacher:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
    else:
        model.train()
        
    return model


# ------------------------------------------------------------------------------
# STEP 5: The Main Distillation Training Loop
# ------------------------------------------------------------------------------
def run_knowledge_distillation(teacher_params, student_params, teacher_ckpt, student_ckpt, train_file_list, epochs, model_name, alpha=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading Teacher Model...")
    teacher = load_model(teacher_params, teacher_ckpt, device, is_teacher=True)
    
    print(f"Loading Student Model ({model_name})...")
    student = load_model(student_params, student_ckpt, device, is_teacher=False)
    
    optimizer = optim.Adam(student.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    dataset = ERA5MultiYearDataset(train_file_list)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=4, pin_memory=True)

    print("Starting Knowledge Distillation...")

    for epoch in range(epochs):
        epoch_loss = 0
        for i, (x, true_y) in enumerate(loader):
            x, true_y = x.to(device).float(), true_y.to(device).float()
            
            optimizer.zero_grad()
            
            # Get Teacher's soft targets (No gradients needed here)
            with torch.no_grad():
                teacher_pred = teacher(x)
                
            # Get Student's predictions
            student_pred = student(x)
            
            # Calculate KD Loss
            loss, t_loss, teach_loss = knowledge_distillation_loss(student_pred, teacher_pred, true_y, alpha=alpha)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i}/{len(loader)}], Total Loss: {loss.item():.6f} (True: {t_loss.item():.6f}, Teach: {teach_loss.item():.6f})")
                
        scheduler.step()

        # Save checkpoint after each epoch
        print(f'Running epoch {epoch+1} benchmark...')
        out_dir = os.path.join("weights", "arshad", "KD_4y_7alpha_20_epoch", model_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{model_name}_epoch_{epoch+1}.ckpt")
        torch.save({'model_state': student.state_dict()}, out_path)
        
        try:
            run_full_year_benchmark(student_params, out_path, "data/out_of_sample/2018.h5", num_steps=1)
        except Exception as e:
            print(f"Benchmarking failed: {e}")

class ParamsObject:
    def __init__(self, **entries):
        self.__dict__.update(entries)
        self.in_channels = entries.get('in_channels', entries.get('N_in_channels'))
        self.out_channels = entries.get('out_channels', entries.get('N_out_channels'))
        self.patch_size = entries.get('patch_size')
        self.num_blocks = entries.get('num_blocks')
        self.embed_dim = entries.get('embed_dim')
        self.depth = entries.get('depth')
        self.img_size = entries.get('img_size')

if __name__ == "__main__":
    base_params = {
        'patch_size': 8, 'embed_dim': 768, 'num_blocks': 8,
        'in_channels': 20, 'out_channels': 20, 'img_size': (720, 1440),
    }
    
    # Teacher is ALWAYS depth 12
    teacher_params_dict = base_params.copy()
    teacher_params_dict['depth'] = 12
    teacher_params = ParamsObject(**teacher_params_dict)
    teacher_ckpt = "weights/backbone.ckpt"

    training_files = [
        "../../../Dataset-downloader-converter/physicsnemo/examples/weather/dataset_download/arshad_version/hdf5_data/train/2017.h5",
        "../../../Dataset-downloader-converter/physicsnemo/examples/weather/dataset_download/arshad_version/hdf5_data/train/2015.h5",
        "../../../Dataset-downloader-converter/physicsnemo/examples/weather/dataset_download/arshad_version/hdf5_data/train/2010.h5",
        "../../../Dataset-downloader-converter/physicsnemo/examples/weather/dataset_download/arshad_version/hdf5_data/train/2019.h5",
    ]

    # Only running for a few pruned models as an example, user can modify list
    models_to_distill = [
        {"name": "pruned_1_layer_kd", "depth": 11, "ckpt": "weights/arshad/pruned_1_layer.ckpt"},
        {"name": "pruned_3_layer_kd", "depth": 9, "ckpt": "weights/arshad/pruned_3_layer.ckpt"},
        {"name": "pruned_6_layer_kd", "depth": 6, "ckpt": "weights/arshad/pruned_6_layer.ckpt"},
    ]

    epochs = 20
    alpha = 0.7  # 80% teacher mimicry, 20% ground truth matching

    for model_info in models_to_distill:
        print(f"\n{'='*50}\nStarting Knowledge Distillation for {model_info['name']}\n{'='*50}")
        
        student_params_dict = base_params.copy()
        student_params_dict['depth'] = model_info['depth']
        student_params = ParamsObject(**student_params_dict)
        
        run_knowledge_distillation(
            teacher_params, student_params, 
            teacher_ckpt, model_info['ckpt'], 
            training_files, epochs, model_info['name'], alpha=alpha
        )
