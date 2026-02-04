"""Generate boxplots comparing sentiment feature distributions for Up vs Down days."""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

TICKERS = ["AAPL", "AMZN", "MSFT", "NFLX", "TSLA"]
MODELS = ["finbert", "roberta", "deberta", "svm", "rf", "lr"]
FEATURES_PER_MODEL = [
    "{}_count_positive",
    "{}_count_negative",
    "{}_count_neutral",
    "{}_label_positive_sum",
    "{}_label_negative_sum",
    "{}_label_neutral_sum",
    "{}_majority_vote",
]

DATA_DIR = "data/processed"
OUTPUT_DIR = "reports/output/boxplots"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for ticker in TICKERS:
        path = os.path.join(DATA_DIR, f"{ticker}_preprocessed_dataset_with_features.csv")
        df = pd.read_csv(path)
        df["Direction"] = df["Binary_Price"].map({0: "Down", 1: "Up"})

        for model in MODELS:
            features = [f.format(model) for f in FEATURES_PER_MODEL]
            features = [f for f in features if f in df.columns]
            n = len(features)
            if n == 0:
                continue

            fig, axes = plt.subplots(2, 4, figsize=(18, 8))
            axes = axes.flatten()
            fig.suptitle(f"{ticker} — {model} sentiment features: Up vs Down", fontsize=14)

            for i, feat in enumerate(features):
                ax = axes[i]
                sns.boxplot(data=df, x="Direction", y=feat, order=["Down", "Up"], ax=ax)
                ax.set_title(feat.replace(f"{model}_", ""), fontsize=10)
                ax.set_xlabel("")

            # Add total_news_count in the last subplot for the first model
            if model == MODELS[0] and "total_news_count" in df.columns:
                ax = axes[len(features)]
                sns.boxplot(
                    data=df, x="Direction", y="total_news_count", order=["Down", "Up"], ax=ax
                )
                ax.set_title("total_news_count", fontsize=10)
                ax.set_xlabel("")
                for j in range(len(features) + 1, len(axes)):
                    axes[j].set_visible(False)
            else:
                for j in range(len(features), len(axes)):
                    axes[j].set_visible(False)

            plt.tight_layout()
            out = os.path.join(OUTPUT_DIR, f"{ticker}_{model}_up_vs_down.png")
            fig.savefig(out, dpi=150)
            plt.close(fig)
            print(f"Saved {out}")

        # Separate total_news_count plot
        if "total_news_count" in df.columns:
            fig, ax = plt.subplots(figsize=(5, 5))
            sns.boxplot(data=df, x="Direction", y="total_news_count", order=["Down", "Up"], ax=ax)
            ax.set_title(f"{ticker} — total_news_count: Up vs Down")
            plt.tight_layout()
            out = os.path.join(OUTPUT_DIR, f"{ticker}_news_count_up_vs_down.png")
            fig.savefig(out, dpi=150)
            plt.close(fig)
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
