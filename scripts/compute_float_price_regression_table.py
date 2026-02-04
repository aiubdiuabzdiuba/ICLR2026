#!/usr/bin/env python3
"""
Float Price Regression Table Generator

Generates a table showing MAE (avg, sd) and RSE (avg, sd) metrics for Float_Price
regression across sentiment models and architectures.

Rows: NS (No Sentiment), FinBERT, DeBERTa, RoBERTa, LR, RF, SVM
Columns: LSTM, PatchTST, TimesNet, tPatchGNN
"""

import ast
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


class FloatPriceRegressionTableGenerator:
    def __init__(self, base_output_dir: str = "reports/output"):
        self.base_output_dir = Path(base_output_dir)

        # Architectures with sentiment features
        self.architectures_with_sentiment = {
            "LSTM": "LSTM",
            "PatchTST": "PatchTST",
            "TimesNet": "TimesNet",
            "tPatchGNN": "tPatchGNN",
        }

        # Architectures without sentiment features (No Sentiment / NS)
        self.architectures_no_sentiment = {
            "LSTM": "LSTM_price",
            "PatchTST": "PatchTST_wo_sentiment",
            "TimesNet": "TimesNet_wo_sentiment",
            "tPatchGNN": "tPatchGNN_wo_sentiment",
        }

        self.seeds = ["16", "32", "64", "128", "256", "512", "1024", "2048", "4096", "8192"]
        self.tickers = ["AAPL", "AMZN", "MSFT", "NFLX", "TSLA"]
        self.sentiment_models = ["finbert", "deberta", "roberta", "lr", "rf", "svm"]

        # Display names for sentiment models
        self.sentiment_display_names = {
            "NS": "NS",
            "finbert": "FinBERT",
            "deberta": "DeBERTa",
            "roberta": "RoBERTa",
            "lr": "LR",
            "rf": "RF",
            "svm": "SVM",
        }

        # Results storage: {arch: {sentiment: {'mae': [], 'rse': []}}}
        self.results = defaultdict(lambda: defaultdict(lambda: {"mae": [], "rse": []}))

    def parse_metrics_from_file(self, file_path: Path) -> dict | None:
        """Parse metrics from a prediction result text file."""
        try:
            with open(file_path, "r") as f:
                content = f.read()

            metrics_match = re.search(r"Metrics: ({.*})", content, re.DOTALL)
            if not metrics_match:
                return None

            metrics_str = metrics_match.group(1)

            # Try ast.literal_eval first
            try:
                return ast.literal_eval(metrics_str)
            except Exception:
                # Fall back to safe eval for inf/nan values
                safe_dict = {
                    "__builtins__": {},
                    "inf": float("inf"),
                    "nan": float("nan"),
                    "-inf": float("-inf"),
                }
                return eval(metrics_str, safe_dict)
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return None

    def extract_metrics(self, metrics: dict) -> tuple[float, float]:
        """Extract MAE and RSE from metrics dict."""
        mae = metrics.get("MAE", np.nan)
        rse = metrics.get("RSE", np.nan)

        # Handle inf values
        if mae == float("inf") or mae == float("-inf"):
            mae = np.nan
        if rse == float("inf") or rse == float("-inf"):
            rse = np.nan

        return mae, rse

    def collect_sentiment_results(self):
        """Collect results for all sentiment models across architectures."""
        print("Collecting sentiment model results...")

        for arch_display, arch_folder in self.architectures_with_sentiment.items():
            arch_dir = self.base_output_dir / arch_folder

            if not arch_dir.exists():
                print(f"  Directory not found: {arch_dir}")
                continue

            for sentiment in self.sentiment_models:
                for seed in self.seeds:
                    seed_dir = arch_dir / seed
                    if not seed_dir.exists():
                        continue

                    for ticker in self.tickers:
                        filename = f"{ticker}_{sentiment}_Float_Price_pred_vs_true.txt"
                        file_path = seed_dir / filename

                        if file_path.exists():
                            metrics = self.parse_metrics_from_file(file_path)
                            if metrics:
                                mae, rse = self.extract_metrics(metrics)
                                if not np.isnan(mae):
                                    self.results[arch_display][sentiment]["mae"].append(mae)
                                if not np.isnan(rse):
                                    self.results[arch_display][sentiment]["rse"].append(rse)

            print(f"  {arch_display}: collected {len(self.sentiment_models)} sentiment models")

    def collect_no_sentiment_results(self):
        """Collect results for No Sentiment (NS) baseline across architectures."""
        print("Collecting No Sentiment (NS) results...")

        for arch_display, arch_folder in self.architectures_no_sentiment.items():
            arch_dir = self.base_output_dir / arch_folder

            if not arch_dir.exists():
                print(f"  Directory not found: {arch_dir}")
                continue

            for seed in self.seeds:
                seed_dir = arch_dir / seed
                if not seed_dir.exists():
                    continue

                for ticker in self.tickers:
                    # NS folders have sentiment names in filenames but only use Close/Volume
                    # Using 'deberta' as the reference
                    filename = f"{ticker}_deberta_Float_Price_pred_vs_true.txt"
                    file_path = seed_dir / filename

                    if file_path.exists():
                        metrics = self.parse_metrics_from_file(file_path)
                        if metrics:
                            mae, rse = self.extract_metrics(metrics)
                            if not np.isnan(mae):
                                self.results[arch_display]["NS"]["mae"].append(mae)
                            if not np.isnan(rse):
                                self.results[arch_display]["NS"]["rse"].append(rse)

            count = len(self.results[arch_display]["NS"]["mae"])
            print(f"  {arch_display} NS: {count} samples")

    def compute_statistics(self) -> pd.DataFrame:
        """Compute mean and std for each architecture-sentiment combination."""
        rows = []

        # Order: NS first, then sentiment models
        sentiment_order = ["NS"] + self.sentiment_models
        arch_order = ["LSTM", "PatchTST", "TimesNet", "tPatchGNN"]

        for sentiment in sentiment_order:
            row = {"Model": self.sentiment_display_names.get(sentiment, sentiment)}

            for arch in arch_order:
                mae_values = self.results[arch][sentiment]["mae"]
                rse_values = self.results[arch][sentiment]["rse"]

                if mae_values:
                    mae_mean = np.mean(mae_values)
                    mae_std = np.std(mae_values)
                    row[f"{arch}_MAE_mean"] = mae_mean
                    row[f"{arch}_MAE_std"] = mae_std
                    row[f"{arch}_MAE"] = f"{mae_mean:.3f} ± {mae_std:.3f}"
                else:
                    row[f"{arch}_MAE_mean"] = np.nan
                    row[f"{arch}_MAE_std"] = np.nan
                    row[f"{arch}_MAE"] = "N/A"

                if rse_values:
                    rse_mean = np.mean(rse_values)
                    rse_std = np.std(rse_values)
                    row[f"{arch}_RSE_mean"] = rse_mean
                    row[f"{arch}_RSE_std"] = rse_std
                    row[f"{arch}_RSE"] = f"{rse_mean:.3f} ± {rse_std:.3f}"
                else:
                    row[f"{arch}_RSE_mean"] = np.nan
                    row[f"{arch}_RSE_std"] = np.nan
                    row[f"{arch}_RSE"] = "N/A"

                row[f"{arch}_n"] = len(mae_values)

            rows.append(row)

        return pd.DataFrame(rows)

    def save_csv(self, df: pd.DataFrame, output_path: Path):
        """Save results to CSV file."""
        # Create a clean version for CSV with numeric values
        csv_df = df[
            ["Model"]
            + [
                col
                for col in df.columns
                if col != "Model" and ("_mean" in col or "_std" in col or "_n" in col)
            ]
        ]
        csv_df.to_csv(output_path, index=False)
        print(f"CSV saved to: {output_path}")

        # Also save a formatted version
        formatted_cols = ["Model"] + [
            col for col in df.columns if col != "Model" and "_mean" not in col and "_std" not in col
        ]
        formatted_df = df[formatted_cols]
        formatted_path = output_path.parent / (output_path.stem + "_formatted.csv")
        formatted_df.to_csv(formatted_path, index=False)
        print(f"Formatted CSV saved to: {formatted_path}")

    def save_latex(self, df: pd.DataFrame, output_path: Path):
        """Save results as LaTeX table."""
        arch_order = ["LSTM", "PatchTST", "TimesNet", "tPatchGNN"]

        latex_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Float Price Regression: MAE and RSE by Sentiment Model and Architecture}",
            r"\label{tab:float_price_regression}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{l" + "cc" * len(arch_order) + "}",
            r"\toprule",
        ]

        # Header row 1: Architecture names spanning MAE and RSE
        header1 = r"Model"
        for arch in arch_order:
            header1 += f" & \\multicolumn{{2}}{{c}}{{{arch}}}"
        header1 += r" \\"
        latex_lines.append(header1)

        # Header row 2: MAE and RSE for each architecture
        header2 = ""
        for arch in arch_order:
            header2 += f" & MAE (avg, sd) & RSE (avg, sd)"
        header2 += r" \\"
        latex_lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
        latex_lines.append(header2)
        latex_lines.append(r"\midrule")

        # Data rows
        for _, row in df.iterrows():
            line = row["Model"]
            for arch in arch_order:
                mae_str = row.get(f"{arch}_MAE", "N/A")
                rse_str = row.get(f"{arch}_RSE", "N/A")
                # Replace ± with $\pm$ for LaTeX
                mae_str = mae_str.replace("±", r"$\pm$") if isinstance(mae_str, str) else "N/A"
                rse_str = rse_str.replace("±", r"$\pm$") if isinstance(rse_str, str) else "N/A"
                line += f" & {mae_str} & {rse_str}"
            line += r" \\"
            latex_lines.append(line)

        latex_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\end{table}",
            ]
        )

        with open(output_path, "w") as f:
            f.write("\n".join(latex_lines))
        print(f"LaTeX table saved to: {output_path}")

    def print_summary(self, df: pd.DataFrame):
        """Print summary to console."""
        print("\n" + "=" * 120)
        print("FLOAT PRICE REGRESSION RESULTS SUMMARY")
        print("=" * 120)

        arch_order = ["LSTM", "PatchTST", "TimesNet", "tPatchGNN"]

        # Print header
        header = f"{'Model':<10}"
        for arch in arch_order:
            header += f" | {arch:^27}"
        print(header)
        print("-" * 120)

        # Print sub-header
        subheader = f"{'':10}"
        for _ in arch_order:
            subheader += f" | {'MAE':^13}{'RSE':^14}"
        print(subheader)
        print("-" * 120)

        # Print data
        for _, row in df.iterrows():
            line = f"{row['Model']:<10}"
            for arch in arch_order:
                mae_str = row.get(f"{arch}_MAE", "N/A")
                rse_str = row.get(f"{arch}_RSE", "N/A")
                line += f" | {mae_str:^13}{rse_str:^14}"
            print(line)

        print("=" * 120)

    def run(self, output_dir: str = "reports/output/boxplots"):
        """Run the complete analysis and generate outputs."""
        print("Starting Float Price Regression Table Generation...")
        print(f"Base directory: {self.base_output_dir}")

        # Collect all results
        self.collect_no_sentiment_results()
        self.collect_sentiment_results()

        # Compute statistics
        df = self.compute_statistics()

        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save outputs
        self.save_csv(df, output_path / "float_price_regression_table.csv")
        self.save_latex(df, output_path / "float_price_regression_table.tex")

        # Print summary
        self.print_summary(df)

        print(f"\nAnalysis complete! Results saved to: {output_path}")

        return df


def main():
    generator = FloatPriceRegressionTableGenerator()
    return generator.run()


if __name__ == "__main__":
    main()
