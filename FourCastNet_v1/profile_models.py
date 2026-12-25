import time
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add path for models
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from networks.afnonet import AFNONet

def profile_model(depth, num_runs=50):
    params = {
        'patch_size': 8,
        'embed_dim': 768,
        'depth': depth,
        'num_blocks': 8,
        'in_channels': 20, 
        'out_channels': 20, 
        'img_size': (720, 1440)
    }
    
    class ParamsObject:
        def __init__(self, **entries):
            self.__dict__.update(entries)
    
    params_obj = ParamsObject(**params)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AFNONet(params_obj).to(device)
    model.eval()
    
    # Calculate parameter count in Millions
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    
    # Dummy input
    dummy_input = torch.randn(1, 20, 720, 1440).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
            
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Latency Measurement
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    torch.cuda.synchronize()
    
    avg_latency_ms = ((time.time() - start_time) / num_runs) * 1000
    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    
    # Cleanup memory
    del model
    del dummy_input
    torch.cuda.empty_cache()
    
    return param_count, avg_latency_ms, peak_mem_gb

depths = {
    "Original Backbone (12-Layer)": 12,
    "1-Layer Pruned (11-Layer)": 11,
    "3-Layer Pruned (9-Layer)": 9,
    "6-Layer Pruned (6-Layer)": 6
}

results = []
for name, d in depths.items():
    print(f"Profiling {name}...")
    p_count, lat, mem = profile_model(d)
    results.append({
        "Model": name,
        "Parameters (Millions)": p_count,
        "Latency (ms)": lat,
        "Peak VRAM (GB)": mem
    })

df = pd.DataFrame(results)

# Create a figure with 3 subplots side-by-side
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
sns.set_theme(style="whitegrid")

# Plot Parameters
sns.barplot(data=df, x="Model", y="Parameters (Millions)", ax=axes[0], palette="Blues_r")
axes[0].set_title("Model Size (Parameter Count)")
axes[0].tick_params(axis='x', rotation=45)

# Plot Latency
sns.barplot(data=df, x="Model", y="Latency (ms)", ax=axes[1], palette="Oranges_r")
axes[1].set_title("Inference Latency per Step")
axes[1].tick_params(axis='x', rotation=45)

# Plot Memory
sns.barplot(data=df, x="Model", y="Peak VRAM (GB)", ax=axes[2], palette="Greens_r")
axes[2].set_title("Peak GPU Memory Usage")
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
plot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "computational_profile.png")
plt.savefig(plot_path, dpi=150)
print(f"Saved profiling plot to {plot_path}")

print("\n=== Profiling Results ===")
print(df.to_string())
