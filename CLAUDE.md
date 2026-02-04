# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Stock price prediction framework that integrates financial news sentiment analysis with time-series deep learning. Evaluates how sentiment from multiple NLP models affects price prediction across 5 tickers (AAPL, AMZN, MSFT, NFLX, TSLA), 4 target types, 6 sentiment models, 4 architectures, and 10 seeds (~12,000 experiment runs).

## Common Commands

```bash
# Environment setup
make create_environment    # conda env with Python 3.10
make requirements          # pip install -r requirements.txt

# Code quality
make lint                  # ruff format --check && ruff check
make format                # ruff check --fix && ruff format

# Pipeline stages
make sentiment_analysis    # Run sentiment_analysis/main.py
make data                  # Run dataset.py + features.py
make plots                 # EDA visualizations
make run_all               # Train & predict all 4 architectures (scripts/script.sh)
make simulate              # Trading simulation (scripts/trading.sh)
```

Ruff config: line-length 99, isort-style import sorting (`extend-select = ["I"]`).

## Architecture

**Pipeline**: Data Collection → Sentiment Analysis → Feature Engineering → Model Training → Evaluation → Trading Simulation

### Key Modules

- **`stock_prediction/`**: Core ML pipeline
  - `config.py` — path configuration, logging
  - `dataset.py` / `dataset_pipeline.py` — data loading, MinMaxScaler normalization, sequence creation (seq_length=30), train/val/test split (64/16/20%)
  - `features.py` — target generation: Float_Price, Binary_Price, Factor_Price, Delta_Price
  - `trading_simulation.py` — ProfitAnalyzer backtesting with ROC-optimal thresholds
  - `modeling/` — each architecture has its own model, train, and predict module (LSTM, PatchTST, TimesNet, tPatchGNN)

- **`sentiment_analysis/`**: NLP pipeline
  - `models/base.py` — BaseSentimentComparison abstract class
  - `models/bert_model.py` — FinBERT, RoBERTa, DeBERTa implementations
  - `trainers/model_trainer.py` — trains SVM, RF, LR on transformer outputs
  - `comparison/` — financial (SEntFiN) and stock news pipelines

- **`layers/`**: Custom neural network components (transformer embeddings, attention, TimesNet conv blocks)

- **`utils/`**: `configs.py` (argparse CLI args), `ExpConfigs.py` (dataclass config), `tools.py` (seeding, EarlyStopping), `metrics.py`

- **`scripts/`**: Shell scripts for batch training (`scripts/{LSTM,PatchTST,TimesNet,tPatchGNN}/train_predict.sh`) and Python analysis scripts

### Training Script Pattern

Each architecture's shell script loops over: 10 seeds × 6 sentiment models × 4 targets × 5 tickers. CLI args defined in `utils/configs.py` include `--seq_length 30`, `--hidden_size 64`, `--num_layers 2`, `--dropout 0.5`, `--lr 0.001`, `--epochs 20`, `--batch_size 32`.

### Adding a New Architecture

1. Create model class in `stock_prediction/modeling/`
2. Create corresponding `train_*.py` and `predict_*.py`
3. Add shell script in `scripts/<ModelName>/train_predict.sh`
4. Wire into `scripts/script.sh`

## Data

Download from Google Drive link in README.md. Place in `data/raw/`:
- `news data/{TICKER}_financial_news.csv`
- `price data/{TICKER}_price_data.csv`
- `human_labeled/SEntFiN-v1.1.csv`

GPU auto-detected via `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
