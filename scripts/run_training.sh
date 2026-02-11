#!/bin/bash
set -e

echo "============================================"
echo "Running QLoRA SFT training"
echo "============================================"

python -m src.training.train_sft --config configs/train_config.yaml

echo ""
echo "============================================"
echo "Training complete! Merging LoRA adapters..."
echo "============================================"

python -m src.training.merge_lora --config configs/train_config.yaml

echo ""
echo "============================================"
echo "Merged model saved to outputs/merged_model/"
echo "============================================"
