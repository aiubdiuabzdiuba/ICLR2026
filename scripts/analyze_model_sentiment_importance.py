#!/usr/bin/env python3
"""
Sentiment Importance Analysis for PatchTST, TimesNet, and tPatchGNN.
Compares each architecture with vs without sentiment features using
Wilcoxon signed-rank tests and Vargha-Delaney A12 effect size.
"""

import os
import re
import ast
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings("ignore")

TICKERS = ["AAPL", "AMZN", "MSFT", "NFLX", "TSLA"]
SENTIMENT_MODELS = ["deberta", "finbert", "lr", "rf", "roberta", "svm"]
OUTPUT_TYPES = ["Binary_Price", "Delta_Price", "Factor_Price", "Float_Price"]
BASE_DIR = "reports/output"

MODELS = [
    ("PatchTST", "PatchTST_wo_sentiment"),
    ("TimesNet", "TimesNet_wo_sentiment"),
    ("tPatchGNN", "tPatchGNN_wo_sentiment"),
]


def parse_metrics_from_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            if "Metrics: " in line:
                metrics_str = line.strip().split("Metrics: ", 1)[1]
                metrics_str = re.sub(r"\binf\b", 'float("inf")', metrics_str)
                metrics_str = re.sub(r"\bnan\b", 'float("nan")', metrics_str)
                allowed = {"__builtins__": {}, "float": float, "inf": float("inf"), "nan": float("nan")}
                return eval(metrics_str, allowed, {})
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
    return None


def extract_file_info(filename):
    base = filename.replace("_pred_vs_true.txt", "")
    parts = base.split("_")
    if len(parts) >= 3:
        return parts[0], parts[1], "_".join(parts[2:])
    return None, None, None


def get_feature_columns(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if "Feature Columns: " in line:
                    return ast.literal_eval(line.split("Feature Columns: ", 1)[1].strip())
    except Exception:
        pass
    return None


def analyze_classification_metrics(metrics):
    if not metrics:
        return {}
    result = {}
    if "auc" in metrics:
        result["AUC"] = metrics["auc"]
    if "accuracy" in metrics:
        result["Accuracy"] = metrics["accuracy"]
    if "classification_report" in metrics:
        w = metrics["classification_report"].get("weighted avg", {})
        for k, label in [("precision", "Precision"), ("recall", "Recall"), ("f1-score", "F1-Score")]:
            if k in w:
                result[label] = w[k]
    return result


def analyze_regression_metrics(metrics):
    if not metrics:
        return {}
    result = {}
    for key in ["RSE", "CORR", "MAE", "MAPE", "RMSE", "MSLE"]:
        v = metrics.get(key)
        if v is not None and not (isinstance(v, float) and (np.isinf(v) or np.isnan(v))):
            result[key] = v
    return result


def collect_variant_results(variant_dir):
    """Collect per-seed per-ticker metrics for a single variant directory."""
    results = {}
    if not os.path.exists(variant_dir):
        print(f"  Warning: {variant_dir} does not exist")
        return results

    seed_dirs = [d for d in os.listdir(variant_dir) if d.isdigit() and os.path.isdir(os.path.join(variant_dir, d))]
    if not seed_dirs:
        seed_dirs = ["main"]

    for seed in sorted(seed_dirs):
        seed_path = os.path.join(variant_dir, seed) if seed != "main" else variant_dir
        if not os.path.isdir(seed_path):
            continue
        results[seed] = {}
        for f in os.listdir(seed_path):
            if not f.endswith("_pred_vs_true.txt"):
                continue
            ticker, sentiment_model, output_type = extract_file_info(f)
            if ticker not in TICKERS or sentiment_model not in SENTIMENT_MODELS or output_type not in OUTPUT_TYPES:
                continue
            raw = parse_metrics_from_file(os.path.join(seed_path, f))
            if not raw:
                continue
            processed = analyze_classification_metrics(raw) if output_type == "Binary_Price" else analyze_regression_metrics(raw)
            features = get_feature_columns(os.path.join(seed_path, f))
            results[seed].setdefault(sentiment_model, {}).setdefault(output_type, {})[ticker] = {
                "metrics": processed,
                "features": features,
            }
    return results


def vargha_delaney_a12(x, y):
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0.5
    total = 0.0
    for xi in x:
        for yj in y:
            if xi > yj:
                total += 1.0
            elif xi == yj:
                total += 0.5
    return total / (m * n)


def run_tests_for_pair(results_a, results_b, variant_a_name, variant_b_name):
    """Run statistical tests between two variants."""
    stat_results = []

    for sentiment_model in SENTIMENT_MODELS:
        for output_type in OUTPUT_TYPES:
            values_a = {}
            values_b = {}

            common_seeds = sorted(set(results_a.keys()) & set(results_b.keys()))
            for seed in common_seeds:
                for ticker in TICKERS:
                    for data, store in [(results_a, values_a), (results_b, values_b)]:
                        if (seed in data
                                and sentiment_model in data[seed]
                                and output_type in data[seed][sentiment_model]
                                and ticker in data[seed][sentiment_model][output_type]):
                            metrics = data[seed][sentiment_model][output_type][ticker]["metrics"]
                            for m, v in metrics.items():
                                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                                    store.setdefault(m, []).append(v)

            all_metrics = set(values_a.keys()) & set(values_b.keys())
            for metric in sorted(all_metrics):
                arr_a = np.array(values_a[metric])
                arr_b = np.array(values_b[metric])
                if len(arr_a) < 5 or len(arr_b) < 5:
                    continue

                if len(arr_a) == len(arr_b):
                    diff = arr_a - arr_b
                    if np.all(diff == 0):
                        p_value = 1.0
                    else:
                        try:
                            _, p_value = stats.wilcoxon(arr_a, arr_b)
                        except ValueError:
                            _, p_value = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
                    test_name = "Wilcoxon"
                else:
                    _, p_value = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
                    test_name = "Mann-Whitney"

                a12 = vargha_delaney_a12(arr_a, arr_b)

                if p_value < 0.001:
                    sig = "***"
                elif p_value < 0.01:
                    sig = "**"
                elif p_value < 0.05:
                    sig = "*"
                else:
                    sig = "ns"

                stat_results.append({
                    "variant_a": variant_a_name,
                    "variant_b": variant_b_name,
                    "sentiment": sentiment_model,
                    "output_type": output_type,
                    "metric": metric,
                    "n_a": len(arr_a),
                    "n_b": len(arr_b),
                    "mean_a": np.mean(arr_a),
                    "mean_b": np.mean(arr_b),
                    "test": test_name,
                    "p_value": p_value,
                    "a12": a12,
                    "significance": sig,
                })

    return stat_results


def calculate_means(results):
    """Calculate mean metrics across seeds/tickers for a variant."""
    means = {}
    for sentiment_model in SENTIMENT_MODELS:
        means[sentiment_model] = {}
        for output_type in OUTPUT_TYPES:
            all_metrics = {}
            sample_features = None
            for seed in results:
                if sentiment_model in results[seed] and output_type in results[seed][sentiment_model]:
                    for ticker in TICKERS:
                        if ticker in results[seed][sentiment_model][output_type]:
                            entry = results[seed][sentiment_model][output_type][ticker]
                            if entry["features"] and not sample_features:
                                sample_features = entry["features"]
                            for m, v in entry["metrics"].items():
                                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                                    all_metrics.setdefault(m, []).append(v)
            if all_metrics:
                means[sentiment_model][output_type] = {
                    "metrics": {m: np.mean(vs) for m, vs in all_metrics.items()},
                    "features": sample_features or [],
                }
    return means


def format_report(all_data):
    """Generate the full text report."""
    lines = []
    lines.append("=" * 100)
    lines.append("SENTIMENT IMPORTANCE ANALYSIS — PatchTST, TimesNet, tPatchGNN")
    lines.append("=" * 100)
    lines.append("")
    lines.append("Compares each architecture WITH sentiment features vs WITHOUT sentiment features.")
    lines.append("")

    # Feature sets
    lines.append("FEATURE SETS")
    lines.append("-" * 40)
    for arch, arch_wo in MODELS:
        for label, key in [(arch, arch), (arch_wo, arch_wo)]:
            means = all_data[key]["means"]
            sample = None
            for sm in SENTIMENT_MODELS:
                for ot in OUTPUT_TYPES:
                    if ot in means[sm] and means[sm][ot]["features"]:
                        sample = means[sm][ot]["features"]
                        break
                if sample:
                    break
            if sample:
                lines.append(f"{label}: {len(sample)} features — {sample}")
        lines.append("")

    # Performance tables per architecture
    for arch, arch_wo in MODELS:
        lines.append(f"{'=' * 100}")
        lines.append(f"PERFORMANCE COMPARISON: {arch} vs {arch_wo}")
        lines.append(f"{'=' * 100}")
        lines.append("")

        means_a = all_data[arch]["means"]
        means_b = all_data[arch_wo]["means"]

        for output_type in OUTPUT_TYPES:
            all_metrics = set()
            for means in [means_a, means_b]:
                for sm in SENTIMENT_MODELS:
                    if output_type in means[sm]:
                        all_metrics.update(means[sm][output_type]["metrics"].keys())
            if not all_metrics:
                continue
            all_metrics = sorted(all_metrics)

            lines.append(f"  {output_type}")
            header = f"  {'Variant':<25} {'Sentiment':<10}"
            for m in all_metrics:
                header += f" {m:<10}"
            lines.append(header)
            lines.append("  " + "-" * (len(header) - 2))

            for label, means in [(arch, means_a), (arch_wo, means_b)]:
                for sm in SENTIMENT_MODELS:
                    if output_type not in means[sm]:
                        continue
                    row = f"  {label:<25} {sm:<10}"
                    for m in all_metrics:
                        v = means[sm][output_type]["metrics"].get(m)
                        row += f" {v:<10.4f}" if isinstance(v, (int, float)) else f" {'N/A':<10}"
                    lines.append(row)
            lines.append("")

    # Statistical tests
    lines.append("=" * 130)
    lines.append("STATISTICAL SIGNIFICANCE TESTS")
    lines.append("=" * 130)
    lines.append("")
    lines.append("Test: Wilcoxon signed-rank (paired) / Mann-Whitney U (unpaired fallback)")
    lines.append("Effect size: Vargha-Delaney A12 (>0.5 means variant_a tends higher)")
    lines.append("Significance: *** p<0.001, ** p<0.01, * p<0.05, ns not significant")
    lines.append("")

    header = (
        f"{'Variant_A':<25} {'Variant_B':<25} {'Sentiment':<10} "
        f"{'Output':<15} {'Metric':<12} {'Mean_A':>8} {'Mean_B':>8} "
        f"{'N':>4} {'Test':<12} {'p-value':>10} {'A12':>6} {'Sig':>4}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    all_stat = []
    for arch, arch_wo in MODELS:
        pair_stats = all_data[arch]["stats"]
        all_stat.extend(pair_stats)
        for r in pair_stats:
            row = (
                f"{r['variant_a']:<25} {r['variant_b']:<25} {r['sentiment']:<10} "
                f"{r['output_type']:<15} {r['metric']:<12} {r['mean_a']:>8.4f} {r['mean_b']:>8.4f} "
                f"{r['n_a']:>4} {r['test']:<12} {r['p_value']:>10.6f} {r['a12']:>6.3f} {r['significance']:>4}"
            )
            lines.append(row)

    lines.append("")
    lines.append("SIGNIFICANCE SUMMARY")
    lines.append("-" * 70)
    for arch, arch_wo in MODELS:
        pair_stats = all_data[arch]["stats"]
        total = len(pair_stats)
        sig = sum(1 for r in pair_stats if r["significance"] != "ns")
        lines.append(f"  {arch} vs {arch_wo}: {sig}/{total} significant comparisons")

    # Per output-type breakdown
    lines.append("")
    lines.append("SIGNIFICANCE BY OUTPUT TYPE")
    lines.append("-" * 70)
    for arch, arch_wo in MODELS:
        lines.append(f"  {arch} vs {arch_wo}:")
        pair_stats = all_data[arch]["stats"]
        for ot in OUTPUT_TYPES:
            ot_stats = [r for r in pair_stats if r["output_type"] == ot]
            total = len(ot_stats)
            sig = sum(1 for r in ot_stats if r["significance"] != "ns")
            lines.append(f"    {ot:<20}: {sig}/{total} significant")
        lines.append("")

    lines.append("Analysis complete!")
    return "\n".join(lines)


def main():
    print("Sentiment Importance Analysis — PatchTST, TimesNet, tPatchGNN")
    print("=" * 60)
    print()

    all_data = {}

    for arch, arch_wo in MODELS:
        print(f"Collecting {arch}...")
        results_a = collect_variant_results(os.path.join(BASE_DIR, arch))
        print(f"  {len(results_a)} seed directories")

        print(f"Collecting {arch_wo}...")
        results_b = collect_variant_results(os.path.join(BASE_DIR, arch_wo))
        print(f"  {len(results_b)} seed directories")

        print(f"Running tests: {arch} vs {arch_wo}...")
        stat_results = run_tests_for_pair(results_a, results_b, arch, arch_wo)

        all_data[arch] = {
            "results": results_a,
            "means": calculate_means(results_a),
            "stats": stat_results,
        }
        all_data[arch_wo] = {
            "results": results_b,
            "means": calculate_means(results_b),
        }

    report = format_report(all_data)

    report_file = "reports/output/model_sentiment_importance_analysis.txt"
    os.makedirs(os.path.dirname(report_file), exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nReport saved to: {report_file}")


if __name__ == "__main__":
    main()
