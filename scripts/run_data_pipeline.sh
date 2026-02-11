#!/bin/bash
set -e

echo "============================================"
echo "Running data pipeline"
echo "============================================"

echo ""
echo "Step 1: Downloading datasets..."
python -m src.data.download --config configs/data_config.yaml

echo ""
echo "Step 2: Filtering for React/frontend content..."
python -m src.data.filter_frontend --config configs/data_config.yaml

echo ""
echo "Step 3: Formatting to SFT chat format..."
python -m src.data.format_sft --config configs/data_config.yaml

echo ""
echo "Step 4: Quality filtering..."
python -m src.data.quality_filter --config configs/data_config.yaml

echo ""
echo "Step 5: Merging and splitting..."
python -m src.data.merge_datasets --config configs/data_config.yaml

echo ""
echo "============================================"
echo "Data pipeline complete!"
echo "============================================"
