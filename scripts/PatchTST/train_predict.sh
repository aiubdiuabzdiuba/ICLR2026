lr=0.001
epochs=20
dropout=0.5
hidden_size=64
seq_length=30
test_ratio=0.2

# Predicting PatchTST model with each news model and output
for seed in 16 32 64 128 256 512 1024 2048 4096 8192; do
    for model in "deberta" "finbert" "lr" "rf" "roberta" "svm"; do
        for target_column in "Binary_Price" "Float_Price" "Factor_Price" "Delta_Price"; do

            # Set feature columns based on sentiment model
            case $model in
                "deberta")
                    feature_columns="Close Volume"
                    ;;
                "finbert")
                    feature_columns="Close Volume"
                    ;;
                "lr")
                    feature_columns="Close Volume"
                    ;;
                "rf")
                    feature_columns="Close Volume"
                    ;;
                "roberta")
                    feature_columns="Close Volume"
                    ;;
                "svm")
                    feature_columns="Close Volume"
                    ;;
            esac
        
            python stock_prediction/modeling/train_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --data_path data/processed/AAPL_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --scaler_path models/AAPL_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --lr $lr \
                --epochs $epochs \
                --force_retrain \
                --seed $seed

            
            python stock_prediction/modeling/train_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --data_path data/processed/AMZN_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --scaler_path models/AMZN_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --lr $lr \
                --epochs $epochs \
                --seed $seed

            python stock_prediction/modeling/train_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --data_path data/processed/MSFT_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --scaler_path models/MSFT_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --lr $lr \
                --epochs $epochs \
                --seed $seed

            python stock_prediction/modeling/train_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --data_path data/processed/TSLA_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --scaler_path models/TSLA_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --lr $lr \
                --epochs $epochs \
                --seed $seed

            python stock_prediction/modeling/train_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --data_path data/processed/NFLX_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --scaler_path models/NFLX_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --lr $lr \
                --epochs $epochs \
                --seed $seed
            

            python stock_prediction/modeling/predict_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --scaler_path models/AAPL_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --data_path data/processed/AAPL_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --ticker AAPL \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --news_model $model \
                --seed $seed

            
            python stock_prediction/modeling/predict_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --scaler_path models/AMZN_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --data_path data/processed/AMZN_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --ticker AMZN \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --news_model $model \
                --seed $seed

            python stock_prediction/modeling/predict_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --scaler_path models/MSFT_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --data_path data/processed/MSFT_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --ticker MSFT \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --news_model $model \
                --seed $seed

            python stock_prediction/modeling/predict_PatchTST.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --scaler_path models/TSLA_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --data_path data/processed/TSLA_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --ticker TSLA \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --news_model $model \
                --seed $seed

            python stock_prediction/modeling/predict_patchtst.py \
                --model_path models/patchtst_wo_sentiment${target_column}_${model}_model_${seed}.pth \
                --scaler_path models/NFLX_patchtst_wo_sentiment${target_column}_${model}_scaler.pkl \
                --data_path data/processed/NFLX_preprocessed_dataset_with_features.csv \
                --feature_columns $feature_columns \
                --target_column $target_column \
                --ticker NFLX \
                --seq_length $seq_length \
                --hidden_size $hidden_size \
                --dropout $dropout \
                --test_ratio $test_ratio \
                --news_model $model \
                --seed $seed
        done
    done
done