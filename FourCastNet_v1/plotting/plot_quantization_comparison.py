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
RESULTS_DIR  = os.path.join(BASE_DIR, "results", "precision_study")
PLOTS_DIR    = os.path.join(RESULTS_DIR, "plots")  # also save here
ARTIFACT_DIR = PLOTS_DIR

VARIABLES  = ["z500", "t850", "t2m", "u10", "v10"]
VAR_LABELS = {
    "z500": "Z500 (Geopotential Height)", "t850": "T850 (Temp @ 850hPa)",
    "t2m":  "T2M (2m Temperature)",       "u10":  "U10 (Zonal Wind)",
    "v10":  "V10 (Meridional Wind)",
}
MODEL_DISPLAY = {
    "backbone":                   "Backbone (12-Layer)",
    #"pruned_1_layer_kd_epoch_20": "1-Layer KD (4-Year)",
    "pruned_3_layer_kd_epoch_20": "3-Layer KD (4-Year)",
    "pruned_6_layer_kd_epoch_20": "6-Layer KD (4-Year)",
    "pruned_3_layer_ft_epoch_20": "3-Layer FT (4-Year)",
    "pruned_6_layer_ft_epoch_20": "6-Layer FT (4-Year)",
}
MODEL_COLORS = {
    "backbone":                   "black",
    #"pruned_1_layer_kd_epoch_20": "royalblue",
    "pruned_3_layer_kd_epoch_20": "green",
    "pruned_6_layer_kd_epoch_20": "red",
    "pruned_3_layer_ft_epoch_20": "purple",
    "pruned_6_layer_ft_epoch_20": "orange",
}
PREC_DASH   = {"fp32": "-",  "fp16": "--", "pure_fp16": ":"}
PREC_MARKER = {"fp32": "o",  "fp16": "s", "pure_fp16": "^"}
PREC_LABEL  = {"fp32": "FP32 (Full Precision)", "fp16": "FP16 (Half Precision aassrr)", "pure_fp16": "FP16 (Pure 16-bit)"}


def load_all():
    dfs = []
    #for prec in ["fp32", "fp16", "pure_fp16"]:
    for prec in ["fp32", "fp16"]:
        d = os.path.join(RESULTS_DIR, prec)
        if not os.path.isdir(d):
            print(f"[WARN] Missing: {d}")
            continue
        for f in os.listdir(d):
            if not f.endswith(".csv"):
                continue
            df = pd.read_csv(os.path.join(d, f))
            df["precision"] = prec
            if "model_name" not in df.columns:
                df["model_name"] = f.replace("results_", "").replace(".csv", "")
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
            for prec in ["fp32", "fp16", "pure_fp16"]:
                pdf = mdf[mdf["precision"] == prec].sort_values("lead_time_step")
                if pdf.empty:
                    continue
                h   = pdf["lead_time_step"] * 6
                lbl = f"{MODEL_DISPLAY.get(model, model)} — {PREC_LABEL[prec]}"
                axes[0].plot(h, pdf["acc"],  color=color, linestyle=PREC_DASH[prec],
                             marker=PREC_MARKER[prec], markersize=3, lw=1.8, label=lbl)
                axes[1].plot(h, pdf["rmse"], color=color, linestyle=PREC_DASH[prec],
                             marker=PREC_MARKER[prec], markersize=3, lw=1.8, label=lbl)

        for ax, title in zip(axes, ["ACC (higher is better)", "RMSE (lower is better)"]):
            ax.set_xlabel("Lead Time (hours)")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, ncol=2)

        plt.tight_layout()
        out = os.path.join(ARTIFACT_DIR, f"{var}_fp32_vs_fp16_ts.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        # Also save to results folder
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(PLOTS_DIR, f"{var}_fp32_vs_fp16_ts.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out}")


def plot_hardware():
    hw_path = os.path.join(RESULTS_DIR, "hardware_profile.csv")
    pure_hw_path = os.path.join(RESULTS_DIR, "pure_fp16", "hardware_profile.csv")
    
    if not os.path.exists(hw_path):
        print(f"[WARN] Not found: {hw_path}")
        return

    hw = pd.read_csv(hw_path)
    if os.path.exists(pure_hw_path):
        hw = pd.concat([hw, pd.read_csv(pure_hw_path)], ignore_index=True)
        
    hw["model_display"] = hw["model"].map(MODEL_DISPLAY).fillna(hw["model"])
    hw["Precision"]     = hw["precision"].str.upper()

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Hardware Efficiency: Precision Comparison", fontsize=14, fontweight="bold")

    for ax, col, ylabel in [
        (axes[0], "params_M",    "Parameters (Millions)"),
        (axes[1], "latency_ms",  "Latency per Step (ms)"),
        (axes[2], "peak_vram_gb","Peak VRAM (GB)"),
    ]:
        sns.barplot(data=hw, x="model_display", y=col, hue="Precision",
                    palette={"FP32": "steelblue", "FP16": "darkorange", "PURE_FP16": "forestgreen"}, ax=ax)
        ax.set_title(ylabel)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    out = os.path.join(ARTIFACT_DIR, "hardware_fp32_vs_fp16.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(PLOTS_DIR, "hardware_fp32_vs_fp16.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_acc_gap_heatmap(df):
    """Heatmap of average ACC drop from FP32 → Pure FP16 per model × variable."""
    avg  = df.groupby(["model_name", "precision", "variable"])["acc"].mean().reset_index()
    
    if "pure_fp16" not in avg["precision"].values:
        print("[WARN] pure_fp16 not found, skipping heatmap update")
        return
        
    fp32 = avg[avg["precision"] == "fp32"].set_index(["model_name", "variable"])["acc"]
    pure_fp16 = avg[avg["precision"] == "pure_fp16"].set_index(["model_name", "variable"])["acc"]

    gap_pct = ((fp32 - pure_fp16) / fp32 * 100).reset_index()
    gap_pct.columns = ["model_name", "variable", "acc_drop_pct"]
    gap_pct["model_display"] = gap_pct["model_name"].map(MODEL_DISPLAY).fillna(gap_pct["model_name"])

    pivot = gap_pct.pivot(index="model_display", columns="variable", values="acc_drop_pct")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn_r", center=0,
                ax=ax, linewidths=0.5, cbar_kws={"label": "ACC Drop % (FP32→Pure FP16)"})
    ax.set_title("Accuracy Degradation: FP32 → Pure FP16\n(Negative = FP16 is better, Positive = accuracy loss)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Variable")
    ax.set_ylabel("")
    plt.tight_layout()
    out = os.path.join(ARTIFACT_DIR, "acc_gap_heatmap_fp32_pure_fp16.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(PLOTS_DIR, "acc_gap_heatmap_fp32_pure_fp16.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def main():
    print("Loading results...")
    df = load_all()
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
