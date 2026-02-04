"""
Script to calculate accuracy, precision, recall, and F1-score 
for sentiment analysis models (RoBERTa, DeBERTa, FinBERT)
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import os


def calculate_metrics(y_true, y_pred, model_name):
    """
    Calculate and display metrics for a given model
    
    Parameters:
    -----------
    y_true : array-like
        Ground truth labels
    y_pred : array-like
        Predicted labels
    model_name : str
        Name of the model
    
    Returns:
    --------
    dict : Dictionary containing all metrics
    """
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    # Calculate precision, recall, and f1 for each class and average
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Get confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Store results
    results = {
        'model': model_name,
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'precision_weighted': precision_weighted,
        'precision_per_class': precision_per_class,
        'recall_macro': recall_macro,
        'recall_weighted': recall_weighted,
        'recall_per_class': recall_per_class,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm
    }
    
    return results


def print_metrics(results, class_names=['Negative', 'Neutral', 'Positive']):
    """
    Print metrics in a readable format
    
    Parameters:
    -----------
    results : dict
        Dictionary containing metrics
    class_names : list
        Names of the classes
    """
    print(f"\n{'='*70}")
    print(f"Model: {results['model']}")
    print(f"{'='*70}")
    
    print(f"\n{'Overall Metrics:':<30}")
    print(f"{'Accuracy:':<30} {results['accuracy']:.4f}")
    print(f"{'Precision (Macro):':<30} {results['precision_macro']:.4f}")
    print(f"{'Precision (Weighted):':<30} {results['precision_weighted']:.4f}")
    print(f"{'Recall (Macro):':<30} {results['recall_macro']:.4f}")
    print(f"{'Recall (Weighted):':<30} {results['recall_weighted']:.4f}")
    print(f"{'F1-Score (Macro):':<30} {results['f1_macro']:.4f}")
    print(f"{'F1-Score (Weighted):':<30} {results['f1_weighted']:.4f}")
    
    print(f"\n{'Per-Class Metrics:':<30}")
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 55)
    
    for i, class_name in enumerate(class_names):
        if i < len(results['precision_per_class']):
            print(f"{class_name:<15} {results['precision_per_class'][i]:<12.4f} "
                  f"{results['recall_per_class'][i]:<12.4f} {results['f1_per_class'][i]:<12.4f}")
    
    print(f"\n{'Confusion Matrix:':<30}")
    print(f"{'':>15} {'Pred Neg':<12} {'Pred Neu':<12} {'Pred Pos':<12}")
    for i, class_name in enumerate(class_names):
        if i < len(results['confusion_matrix']):
            row = results['confusion_matrix'][i]
            print(f"{('True ' + class_name):<15} ", end="")
            for val in row:
                print(f"{val:<12}", end="")
            print()


def main():
    """
    Main function to load data and calculate metrics for all models
    """
    # Load the dataset
    data_path = r"h:\WALID\CapstoneProject\Code\capstone-stock-prediction\reports\output\SEntFiN-v1.1_sentiment_analysis_results.csv"
    
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Ground truth labels
    y_true = df['original_sentiment'].values
    
    # Define models to evaluate
    models = {
        'RoBERTa': 'roberta_sentiment',
        'DeBERTa': 'deberta_sentiment',
        'FinBERT': 'finbert_sentiment'
    }
    
    # Store all results
    all_results = []
    
    # Calculate metrics for each model
    for model_name, column_name in models.items():
        print(f"\nProcessing {model_name}...")
        
        # Get predictions
        y_pred = df[column_name].values
        
        # Check for missing values
        missing_count = pd.isna(y_pred).sum()
        if missing_count > 0:
            print(f"Warning: {missing_count} missing predictions found for {model_name}")
            # Remove rows with missing predictions
            mask = ~pd.isna(y_pred)
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]
        else:
            y_true_clean = y_true
            y_pred_clean = y_pred
        
        # Calculate metrics
        results = calculate_metrics(y_true_clean, y_pred_clean, model_name)
        all_results.append(results)
        
        # Print metrics
        print_metrics(results)
    
    # Create summary table
    print(f"\n\n{'='*70}")
    print("SUMMARY COMPARISON")
    print(f"{'='*70}\n")
    
    summary_df = pd.DataFrame({
        'Model': [r['model'] for r in all_results],
        'Accuracy': [r['accuracy'] for r in all_results],
        'Precision (Macro)': [r['precision_macro'] for r in all_results],
        'Recall (Macro)': [r['recall_macro'] for r in all_results],
        'F1-Score (Macro)': [r['f1_macro'] for r in all_results],
        'Precision (Weighted)': [r['precision_weighted'] for r in all_results],
        'Recall (Weighted)': [r['recall_weighted'] for r in all_results],
        'F1-Score (Weighted)': [r['f1_weighted'] for r in all_results]
    })
    
    print(summary_df.to_string(index=False))
    
    # Save summary to CSV
    output_dir = r"h:\WALID\CapstoneProject\Code\capstone-stock-prediction\reports\output"
    output_path = os.path.join(output_dir, "sentiment_models_metrics_comparison.csv")
    summary_df.to_csv(output_path, index=False)
    print(f"\n\nSummary saved to: {output_path}")
    
    # Determine best model
    best_accuracy_idx = summary_df['Accuracy'].idxmax()
    best_f1_macro_idx = summary_df['F1-Score (Macro)'].idxmax()
    best_f1_weighted_idx = summary_df['F1-Score (Weighted)'].idxmax()
    
    print(f"\n{'='*70}")
    print("BEST PERFORMING MODELS")
    print(f"{'='*70}")
    print(f"Best Accuracy: {summary_df.loc[best_accuracy_idx, 'Model']} "
          f"({summary_df.loc[best_accuracy_idx, 'Accuracy']:.4f})")
    print(f"Best F1-Score (Macro): {summary_df.loc[best_f1_macro_idx, 'Model']} "
          f"({summary_df.loc[best_f1_macro_idx, 'F1-Score (Macro)']:.4f})")
    print(f"Best F1-Score (Weighted): {summary_df.loc[best_f1_weighted_idx, 'Model']} "
          f"({summary_df.loc[best_f1_weighted_idx, 'F1-Score (Weighted)']:.4f})")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
