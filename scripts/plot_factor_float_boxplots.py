"""Generate boxplots showing RMSE distribution across 10 seeds for Factor_Price and Float_Price.

Creates a figure with 2 rows (Float_Price, Factor_Price) x 5 columns (stocks).
Each subplot shows boxplots grouped by architecture with sentiment models within each group.
"""

import ast
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ARCHITECTURES = ["LSTM", "PatchTST", "TimesNet", "tPatchGNN"]
SENTIMENT_MODELS = ["deberta", "finbert", "lr", "rf", "roberta", "svm"]
TICKERS = ["AAPL", "AMZN", "MSFT", "NFLX", "TSLA"]
TARGET_TYPES = ["Float_Price", "Factor_Price"]
SEEDS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]

BASE_DIR = Path("reports/output")
OUTPUT_DIR = BASE_DIR / "boxplots"


def parse_metrics_file(file_path: Path) -> dict | None:
    """Parse a prediction result file and extract metrics."""
    if not file_path.exists():
        return None

    try:
        with open(file_path) as f:
            content = f.read()

        metrics_match = re.search(r"Metrics:\s*({.+})", content)
        if metrics_match:
            metrics_str = metrics_match.group(1)
            # Replace nan/inf with None for ast.literal_eval compatibility
            metrics_str = re.sub(r"\bnan\b", "None", metrics_str)
            metrics_str = re.sub(r"\binf\b", "None", metrics_str)
            metrics_str = re.sub(r"\b-inf\b", "None", metrics_str)
            metrics = ast.literal_eval(metrics_str)
            return metrics
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return None

    return None


def collect_data() -> pd.DataFrame:
    """Collect RMSE data from all result files."""
    records = []

    for arch in ARCHITECTURES:
        for seed in SEEDS:
            seed_dir = BASE_DIR / arch / str(seed)
            if not seed_dir.exists():
                continue

            for ticker in TICKERS:
                for sentiment in SENTIMENT_MODELS:
                    for target in TARGET_TYPES:
                        filename = f"{ticker}_{sentiment}_{target}_pred_vs_true.txt"
                        file_path = seed_dir / filename

                        metrics = parse_metrics_file(file_path)
                        if metrics and "RMSE" in metrics:
                            records.append(
                                {
                                    "architecture": arch,
                                    "sentiment_model": sentiment,
                                    "ticker": ticker,
                                    "seed": seed,
                                    "target_type": target,
                                    "rmse": metrics["RMSE"],
                                }
                            )

    return pd.DataFrame(records)


def create_boxplots(df: pd.DataFrame) -> None:
    """Create boxplot figure with 2 rows x 5 columns."""
    if df.empty:
        print("No data to plot!")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Color palette for sentiment models
    palette = sns.color_palette("husl", n_colors=len(SENTIMENT_MODELS))
    color_map = dict(zip(SENTIMENT_MODELS, palette))

    fig, axes = plt.subplots(2, 5, figsize=(24, 10))
    fig.suptitle(
        "RMSE Distribution Across 10 Seeds: Factor_Price and Float_Price",
        fontsize=16,
        fontweight="bold",
    )

    for row_idx, target in enumerate(TARGET_TYPES):
        target_df = df[df["target_type"] == target]

        for col_idx, ticker in enumerate(TICKERS):
            ax = axes[row_idx, col_idx]
            ticker_df = target_df[target_df["ticker"] == ticker].copy()

            if ticker_df.empty:
                ax.set_visible(False)
                continue

            # Create a combined column for grouping
            ticker_df["arch_sent"] = (
                ticker_df["architecture"] + "\n" + ticker_df["sentiment_model"]
            )

            # Order for x-axis: architecture groups with sentiment models within
            x_order = []
            for arch in ARCHITECTURES:
                for sent in SENTIMENT_MODELS:
                    x_order.append(f"{arch}\n{sent}")

            # Filter to only existing combinations
            x_order = [x for x in x_order if x in ticker_df["arch_sent"].values]

            if not x_order:
                ax.set_visible(False)
                continue

            # Create boxplot
            sns.boxplot(
                data=ticker_df,
                x="arch_sent",
                y="rmse",
                hue="sentiment_model",
                order=x_order,
                hue_order=SENTIMENT_MODELS,
                palette=color_map,
                ax=ax,
                dodge=False,
                linewidth=0.8,
                fliersize=3,
            )

            ax.set_title(f"{ticker} - {target}", fontsize=11, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("RMSE" if col_idx == 0 else "")

            # Rotate x-axis labels for readability
            ax.tick_params(axis="x", rotation=90, labelsize=6)

            # Add vertical lines to separate architectures
            n_sent = len(SENTIMENT_MODELS)
            for i in range(1, len(ARCHITECTURES)):
                ax.axvline(x=i * n_sent - 0.5, color="gray", linestyle="--", alpha=0.5)

            # Remove individual legends
            ax.legend_.remove() if ax.legend_ else None

    # Add a single legend for the entire figure
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color_map[sent]) for sent in SENTIMENT_MODELS
    ]
    fig.legend(
        handles,
        SENTIMENT_MODELS,
        loc="lower center",
        ncol=len(SENTIMENT_MODELS),
        title="Sentiment Model",
        bbox_to_anchor=(0.5, -0.02),
        fontsize=10,
    )

    # Add architecture labels at the top
    for col_idx, ticker in enumerate(TICKERS):
        ax = axes[0, col_idx]
        if ax.get_visible():
            # Add architecture group labels
            n_sent = len(SENTIMENT_MODELS)
            for i, arch in enumerate(ARCHITECTURES):
                x_pos = i * n_sent + (n_sent - 1) / 2
                ax.text(
                    x_pos,
                    ax.get_ylim()[1] * 1.02,
                    arch,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08, top=0.92)

    output_path = OUTPUT_DIR / "factor_float_price_boxplots_RMSE.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved boxplot to {output_path}")


def create_simplified_boxplots(df: pd.DataFrame) -> None:
    """Create a cleaner boxplot with architecture on x-axis and colored by sentiment model."""
    if df.empty:
        print("No data to plot!")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    palette = sns.color_palette("husl", n_colors=len(SENTIMENT_MODELS))
    color_map = dict(zip(SENTIMENT_MODELS, palette))

    fig, axes = plt.subplots(2, 5, figsize=(22, 10))
    fig.suptitle(
        "RMSE Distribution Across 10 Seeds: Float_Price and Factor_Price",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    for row_idx, target in enumerate(TARGET_TYPES):
        target_df = df[df["target_type"] == target]

        for col_idx, ticker in enumerate(TICKERS):
            ax = axes[row_idx, col_idx]
            ticker_df = target_df[target_df["ticker"] == ticker].copy()

            if ticker_df.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(f"{ticker} - {target}", fontsize=11, fontweight="bold")
                continue

            # Create boxplot with architecture on x-axis, colored by sentiment model
            sns.boxplot(
                data=ticker_df,
                x="architecture",
                y="rmse",
                hue="sentiment_model",
                order=ARCHITECTURES,
                hue_order=SENTIMENT_MODELS,
                palette=color_map,
                ax=ax,
                linewidth=0.8,
                fliersize=3,
            )

            ax.set_title(f"{ticker} - {target}", fontsize=11, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("RMSE" if col_idx == 0 else "")
            ax.tick_params(axis="x", rotation=45)

            # Remove individual legends except for the first plot
            if row_idx != 0 or col_idx != 0:
                ax.legend_.remove() if ax.legend_ else None
            else:
                ax.legend(
                    title="Sentiment",
                    fontsize=7,
                    title_fontsize=8,
                    loc="upper right",
                )

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)

    output_path = OUTPUT_DIR / "factor_float_price_boxplots_RMSE_simplified.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved simplified boxplot to {output_path}")


def print_summary(df: pd.DataFrame) -> None:
    """Print summary statistics of collected data."""
    if df.empty:
        print("No data collected!")
        return

    print("\n" + "=" * 60)
    print("Data Collection Summary")
    print("=" * 60)
    print(f"Total records: {len(df)}")
    print(f"Architectures: {df['architecture'].unique().tolist()}")
    print(f"Sentiment models: {df['sentiment_model'].unique().tolist()}")
    print(f"Tickers: {df['ticker'].unique().tolist()}")
    print(f"Target types: {df['target_type'].unique().tolist()}")
    print(f"Seeds found: {sorted(df['seed'].unique().tolist())}")

    # Count records per combination
    print("\nRecords per architecture x target:")
    print(df.groupby(["architecture", "target_type"]).size().unstack(fill_value=0))

    # RMSE statistics
    print("\nRMSE Statistics by Target Type:")
    print(df.groupby("target_type")["rmse"].describe())


def main():
    print("Collecting data from result files...")
    df = collect_data()

    print_summary(df)

    if not df.empty:
        print("\nGenerating boxplots...")
        create_boxplots(df)
        create_simplified_boxplots(df)

        # Save data to CSV for reference
        csv_path = OUTPUT_DIR / "factor_float_price_rmse_data.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved data to {csv_path}")


if __name__ == "__main__":
    main()
