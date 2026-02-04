#!/bin/bash

for seed in 16 32 64 128 256 512 1024 2048 4096 8192; do
    for run in 'lstm_price'; do
        for model in 'wo_sentiment'; do
            for ticker in 'AMZN' 'AAPL' 'TSLA' 'NFLX' 'MSFT'; do
                echo "Running trading simulation with ${run} for ${ticker} with ${model} model and seed ${seed}"

                feature_columns="Close Volume"


                python stock_prediction/trading_simulation.py \
                    --data_path data/processed/${ticker}_preprocessed_dataset_with_features.csv \
                    --seq_length 30 \
                    --test_ratio 0.2 \
                    --feature_columns $feature_columns \
                    --target_column Binary_Price \
                    --scaler_path models/${ticker}_${run}_Binary_Price_deberta_scaler.pkl \
                    --model_path models/${run}_Binary_Price_deberta_model_${seed}.pth \
                    --ticker ${ticker} \
                    --news_model wo_sentiment \
                    --batch_size 32 \
                    --dropout 0.5 \
                    --seed ${seed}
            done
        done
    done
done