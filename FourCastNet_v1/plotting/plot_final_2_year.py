"""
plot_quantization_comparison.py
================================
Generates comparison figures from the precision study (FP32 vs FP16).
Run after evaluate_full_pipeline.py has completed.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR  = os.path.join(BASE_DIR, "results", "final_results", "2_year")
PLOTS_DIR    = os.path.join(BASE_DIR, "results", "final_results", "plots_2y")
ARTIFACT_DIR = PLOTS_DIR

VARIABLES  = ["z500", "t850", "t2m", "u10", "v10"]
VAR_LABELS = {
    "z500": "Z500 (Geopotential Height)", "t850": "T850 (Temp @ 850hPa)",
    "t2m":  "T2M (2m Temperature)",       "u10":  "U10 (Zonal Wind)",
    "v10":  "V10 (Meridional Wind)",
}
MODEL_DISPLAY = {
    "backbone":                  "Backbone",
    "pruned_3_layer_raw":        "3-Layer Pruned (Raw)",
    "pruned_6_layer_raw":        "6-Layer Pruned (Raw)",
    "pruned_3_layer_kd_epoch_6": "3-Layer KD (2-Year)",
    "pruned_6_layer_kd_epoch_6": "6-Layer KD (2-Year)",
    "pruned_3_layer_ft_epoch_6": "3-Layer FT (2-Year)",
    "pruned_6_layer_ft_epoch_6": "6-Layer FT (2-Year)",
}
MODEL_COLORS = {
    "backbone":                  "black",
    "pruned_3_layer_raw":        "gray",
    "pruned_6_layer_raw":        "silver",
    "pruned_3_layer_kd_epoch_6": "green",
    "pruned_6_layer_kd_epoch_6": "red",
    "pruned_3_layer_ft_epoch_6": "purple",
    "pruned_6_layer_ft_epoch_6": "orange",
}
PREC_DASH   = {"fp32": "-", "fp16": "--"}
PREC_MARKER = {"fp32": "o", "fp16": "s"}
PREC_LABEL  = {"fp32": "FP32", "fp16": "FP16"}


def load_all_results():
    dfs = []
    for prec in ["fp32", "fp16"]:
        d = os.path.join(RESULTS_DIR, prec)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith(".csv") and "hardware" not in f:
                df = pd.read_csv(os.path.join(d, f))
                df["precision"] = prec
                m_name = f.replace("results_", "").replace(".csv", "")
                if m_name not in MODEL_DISPLAY:
                    continue
                df["model_name"] = m_name
                dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def plot_timestep(df):
    """Per-variable ACC and RMSE over lead time — FP32 vs FP16 for each model."""
    for var in VARIABLES:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        fig.suptitle(f"{VAR_LABELS[var]} — FP32 vs FP16 | All Models",
                     fontsize=14, fontweight="bold")

        var_df = df[df["variable"] == var]
        for model, color in MODEL_COLORS.items():
            mdf = var_df[var_df["model_name"] == model]
            if mdf.empty:
                continue
            for prec, ls in PREC_DASH.items():
                p_data = mdf[mdf["precision"] == prec]
                if p_data.empty: continue
                
                label = f"{MODEL_DISPLAY[model]} ({PREC_LABEL[prec]})"
                axes[0].plot(p_data["lead_time_step"] * 6, p_data["acc"], 
                        label=label, color=MODEL_COLORS[model], 
                        linestyle=ls, linewidth=1.5, marker=PREC_MARKER[prec], markersize=3)
                axes[1].plot(p_data["lead_time_step"] * 6, p_data["rmse"], 
                        label=label, color=MODEL_COLORS[model], 
                        linestyle=ls, linewidth=1.5, marker=PREC_MARKER[prec], markersize=3)

        for ax, title in zip(axes, ["ACC (higher is better)", "RMSE (lower is better)"]):
            ax.set_xlabel("Lead Time (hours)")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, ncol=2)

        plt.tight_layout()
        out = os.path.join(ARTIFACT_DIR, f"ft_{var}_fp32_vs_fp16_ts.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        # Also save to results folder
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, f"{var}_fp32_vs_fp16_ts.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out}")


def plot_hardware():
    hw_dfs = []
    for prec in ["fp32", "fp16"]:
        hw_path = os.path.join(RESULTS_DIR, prec, "hardware_profile.csv")
        if os.path.exists(hw_path):
            h = pd.read_csv(hw_path)
            h["precision"] = prec
            hw_dfs.append(h)
            
    if not hw_dfs: return
    hw = pd.concat(hw_dfs, ignore_index=True)
    
    hw = hw[hw["model"].isin(MODEL_DISPLAY.keys())]
    if hw.empty: return
    
    hw["model_display"] = hw["model"].map(MODEL_DISPLAY).fillna(hw["model"])
    hw["Precision"]     = hw["precision"].str.upper()
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Hardware Efficiency: FP32 vs FP16", fontsize=14, fontweight="bold")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Hardware Efficiency: Precision Comparison", fontsize=14, fontweight="bold")

    for ax, col, ylabel in [
        (axes[0], "params_M",    "Parameters (Millions)"),
        (axes[1], "latency_ms",  "Latency per Step (ms)"),
        (axes[2], "peak_vram_gb","Peak VRAM (GB)"),
    ]:
        sns.barplot(data=hw, x="model_display", y=col, hue="Precision", ax=ax, palette={"FP32": "steelblue", "FP16": "darkorange"})
        ax.set_title(ylabel)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    out = os.path.join(ARTIFACT_DIR, "ft_hardware_fp32_vs_fp16.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(PLOTS_DIR, "hardware_fp32_vs_fp16.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_acc_gap_heatmap(df):
    # Accuracy gap heatmap removed for pure FP16
    pass


def main():
    print("Loading results...")
    df = load_all_results()
    if df.empty:
        print("[ERROR] No results found. Run evaluate_full_pipeline.py first.")
        return

    print(f"Loaded {len(df)} rows | {df['model_name'].nunique()} models | {df['precision'].nunique()} precisions")
    print("\n→ Timestep plots...")
    plot_timestep(df)
    print("\n→ Hardware profile chart...")
    plot_hardware()
    print("\n→ ACC gap heatmap...")
    plot_acc_gap_heatmap(df)
    print("\nAll figures saved.")


if __name__ == "__main__":
    main()
