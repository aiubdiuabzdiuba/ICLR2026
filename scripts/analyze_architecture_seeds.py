#!/usr/bin/env python3
"""
Architecture Seed Analysis Script
Analyzes the mean performance across different seeds for PatchTST, TimesNet, and tPatchGNN architectures.
"""

import os
import re
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class ArchitectureSeedAnalyzer:
    def __init__(self, base_output_dir):
        self.base_output_dir = Path(base_output_dir)
        self.architectures = ['PatchTST_wo_sentiment', 'TimesNet_wo_sentiment', 'tPatchGNN_wo_sentiment','LSTM_price']
        self.seeds = ['16', '32', '64', '128', '256', '512', '1024', '2048', '4096', '8192']
        self.tickers = ['AAPL', 'AMZN', 'MSFT', 'NFLX', 'TSLA']
        self.sentiment_models = ['deberta']
        self.output_types = ['Binary_Price', 'Delta_Price', 'Factor_Price', 'Float_Price']
        self.results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        
    def parse_metrics_from_file(self, file_path):
        """Parse metrics from a text file with robust handling of inf/nan values."""
        try:
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Find the Metrics line and extract the dictionary
            metrics_match = re.search(r'Metrics: ({.*})', content, re.DOTALL)
            if not metrics_match:
                print(f"No metrics found in {file_path}")
                return None
                
            metrics_str = metrics_match.group(1)
            
            # Try ast.literal_eval first (safest)
            try:
                metrics = ast.literal_eval(metrics_str)
                return metrics
            except Exception as e:
                # If ast.literal_eval fails, try safe eval with inf/nan support
                try:
                    safe_dict = {
                        "__builtins__": {},
                        "inf": float('inf'),
                        "nan": float('nan'),
                        "-inf": float('-inf')
                    }
                    metrics = eval(metrics_str, safe_dict)
                    return metrics
                except Exception as eval_error:
                    print(f"Error parsing metrics in {file_path}: {eval_error}")
                    return None
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            return None
    
    def extract_key_metrics(self, metrics, output_type):
        """Extract key metrics based on output type (classification vs regression)."""
        if not metrics:
            return {}
            
        if output_type == 'Binary_Price':
            # Classification metrics
            key_metrics = {}
            if 'auc' in metrics:
                key_metrics['auc'] = metrics['auc']
            if 'accuracy' in metrics:
                key_metrics['accuracy'] = metrics['accuracy']
            if 'classification_report' in metrics and '1.0' in metrics['classification_report']:
                report = metrics['classification_report']['1.0']
                key_metrics['precision'] = report.get('precision', np.nan)
                key_metrics['recall'] = report.get('recall', np.nan)
                key_metrics['f1_score'] = report.get('f1-score', np.nan)
            return key_metrics
        else:
            # Regression metrics for Delta_Price, Factor_Price, Float_Price
            key_metrics = {}
            for metric in ['RSE', 'CORR', 'MAE', 'MAPE', 'RMSE', 'MSLE']:
                if metric in metrics:
                    value = metrics[metric]
                    # Handle inf values
                    if value == float('inf') or value == float('-inf'):
                        key_metrics[metric] = np.nan
                    else:
                        key_metrics[metric] = value
                else:
                    key_metrics[metric] = np.nan
            return key_metrics
    
    def collect_all_results(self):
        """Collect results from all architecture/seed combinations."""
        print("Collecting results from all architectures and seeds...")
        
        for architecture in self.architectures:
            arch_dir = self.base_output_dir / architecture
            if not arch_dir.exists():
                print(f"Architecture directory not found: {arch_dir}")
                continue
                
            for seed in self.seeds:
                seed_dir = arch_dir / seed
                if not seed_dir.exists():
                    print(f"Seed directory not found: {seed_dir}")
                    continue
                    
                for ticker in self.tickers:
                    for sentiment in self.sentiment_models:
                        for output_type in self.output_types:
                            # Construct filename
                            filename = f"{ticker}_{sentiment}_{output_type}_pred_vs_true.txt"
                            file_path = seed_dir / filename
                            
                            if file_path.exists():
                                # Parse metrics
                                metrics = self.parse_metrics_from_file(file_path)
                                if metrics:
                                    key_metrics = self.extract_key_metrics(metrics, output_type)
                                    
                                    # Store results
                                    arch_name = architecture.replace('_wo_sentiment', '')
                                    self.results[arch_name][output_type][f"{ticker}_{sentiment}_{seed}"] = key_metrics
                                else:
                                    print(f"Failed to parse metrics from {file_path}")
                            else:
                                print(f"File not found: {file_path}")
    
    def calculate_seed_means(self):
        """Calculate means across seeds for each architecture and output type."""
        print("Calculating seed means...")
        
        classification_results = []
        regression_results = []
        
        for architecture in self.results:
            for output_type in self.results[architecture]:
                data = self.results[architecture][output_type]
                
                if output_type == 'Binary_Price':
                    # Classification metrics
                    df = pd.DataFrame(data).T
                    if not df.empty:
                        means = df.mean()
                        result = {
                            'Architecture': architecture,
                            'Output_Type': output_type,
                            'Mean_AUC': means.get('auc', np.nan),
                            'Mean_Accuracy': means.get('accuracy', np.nan),
                            'Mean_Precision': means.get('precision', np.nan),
                            'Mean_Recall': means.get('recall', np.nan),
                            'Mean_F1_Score': means.get('f1_score', np.nan),
                            'Sample_Count': len(df)
                        }
                        classification_results.append(result)
                else:
                    # Regression metrics
                    df = pd.DataFrame(data).T
                    if not df.empty:
                        means = df.mean()
                        result = {
                            'Architecture': architecture,
                            'Output_Type': output_type,
                            'Mean_RSE': means.get('RSE', np.nan),
                            'Mean_CORR': means.get('CORR', np.nan),
                            'Mean_MAE': means.get('MAE', np.nan),
                            'Mean_MAPE': means.get('MAPE', np.nan),
                            'Mean_RMSE': means.get('RMSE', np.nan),
                            'Mean_MSLE': means.get('MSLE', np.nan),
                            'Sample_Count': len(df)
                        }
                        regression_results.append(result)
        
        return classification_results, regression_results
    
    def create_summary_dataframes(self):
        """Create summary DataFrames for classification and regression results."""
        print("Creating summary DataFrames...")
        
        classification_results, regression_results = self.calculate_seed_means()
        
        classification_df = pd.DataFrame(classification_results)
        regression_df = pd.DataFrame(regression_results)
        
        return classification_df, regression_df
    
    def save_results(self, output_dir, classification_df, regression_df):
        """Save results to CSV files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save classification results
        if not classification_df.empty:
            classification_file = output_path / "architecture_seed_analysis_classification.csv"
            classification_df.to_csv(classification_file, index=False)
            print(f"Classification results saved to: {classification_file}")
        
        # Save regression results
        if not regression_df.empty:
            regression_file = output_path / "architecture_seed_analysis_regression.csv"
            regression_df.to_csv(regression_file, index=False)
            print(f"Regression results saved to: {regression_file}")
    
    def create_visualizations(self, output_dir, classification_df, regression_df):
        """Create visualizations for the analysis results."""
        if classification_df.empty:
            print("No classification data to visualize")
            return
            
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create classification metrics comparison
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Architecture Performance Comparison - Binary Price Classification', fontsize=16, fontweight='bold')
        
        metrics = ['Mean_AUC', 'Mean_Accuracy', 'Mean_Precision', 'Mean_Recall', 'Mean_F1_Score']
        
        for i, metric in enumerate(metrics):
            row = i // 3
            col = i % 3
            
            if i < len(metrics):
                ax = axes[row, col]
                data_to_plot = classification_df.pivot(index='Architecture', columns='Output_Type', values=metric)
                
                if not data_to_plot.empty:
                    data_to_plot.plot(kind='bar', ax=ax, rot=45)
                    ax.set_title(f'{metric.replace("Mean_", "")}', fontweight='bold')
                    ax.set_ylabel('Score')
                    ax.legend(title='Output Type')
                    ax.grid(True, alpha=0.3)
                    
                    # Add value labels on bars
                    for container in ax.containers:
                        ax.bar_label(container, fmt='%.3f', rotation=90, fontsize=8)
        
        # Hide the last subplot if not needed
        if len(metrics) < 6:
            axes[1, 2].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_path / "architecture_classification_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create sample count visualization
        plt.figure(figsize=(12, 6))
        sample_data = classification_df.pivot(index='Architecture', columns='Output_Type', values='Sample_Count')
        sample_data.plot(kind='bar', rot=45)
        plt.title('Sample Count by Architecture and Output Type', fontweight='bold')
        plt.ylabel('Number of Samples')
        plt.legend(title='Output Type')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / "sample_count_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualizations saved to: {output_path}")
    
    def print_summary_stats(self, classification_df, regression_df):
        """Print summary statistics."""
        print("\n" + "="*80)
        print("ARCHITECTURE SEED ANALYSIS SUMMARY")
        print("="*80)
        
        if not classification_df.empty:
            print("\nCLASSIFICATION RESULTS (Binary_Price):")
            print("-" * 50)
            for _, row in classification_df.iterrows():
                print(f"\n{row['Architecture']} - {row['Output_Type']}:")
                print(f"  Mean AUC: {row['Mean_AUC']:.4f}")
                print(f"  Mean Accuracy: {row['Mean_Accuracy']:.4f}")
                print(f"  Mean Precision: {row['Mean_Precision']:.4f}")
                print(f"  Mean Recall: {row['Mean_Recall']:.4f}")
                print(f"  Mean F1-Score: {row['Mean_F1_Score']:.4f}")
                print(f"  Sample Count: {row['Sample_Count']}")
        
        if not regression_df.empty:
            print("\nREGRESSION RESULTS (Delta/Factor/Float Price):")
            print("-" * 50)
            for _, row in regression_df.iterrows():
                print(f"\n{row['Architecture']} - {row['Output_Type']}:")
                print(f"  Mean RSE: {row['Mean_RSE']:.4f}")
                print(f"  Mean CORR: {row['Mean_CORR']:.4f}")
                print(f"  Mean MAE: {row['Mean_MAE']:.4f}")
                print(f"  Mean RMSE: {row['Mean_RMSE']:.4f}")
                print(f"  Sample Count: {row['Sample_Count']}")
    
    def run_analysis(self, output_dir="reports/output/architecture_seed_analysis"):
        """Run the complete analysis."""
        print("Starting Architecture Seed Analysis...")
        print(f"Base directory: {self.base_output_dir}")
        print(f"Output directory: {output_dir}")
        
        # Collect all results
        self.collect_all_results()
        
        # Create summary dataframes
        classification_df, regression_df = self.create_summary_dataframes()
        
        # Save results
        self.save_results(output_dir, classification_df, regression_df)
        
        # Create visualizations (only for classification data)
        self.create_visualizations(output_dir, classification_df, regression_df)
        
        # Print summary
        self.print_summary_stats(classification_df, regression_df)
        
        print(f"\nAnalysis complete! Results saved to: {output_dir}")
        
        return classification_df, regression_df

def main():
    """Main function to run the analysis."""
    # Set up paths
    base_output_dir = "reports/output"
    output_dir = "reports/output/architecture_seed_analysis"
    
    # Create analyzer instance
    analyzer = ArchitectureSeedAnalyzer(base_output_dir)
    
    # Run analysis
    classification_df, regression_df = analyzer.run_analysis(output_dir)
    
    return classification_df, regression_df

if __name__ == "__main__":
    classification_results, regression_results = main()
