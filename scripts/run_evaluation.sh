#!/bin/bash
set -e

echo "============================================"
echo "Running evaluation suite"
echo "============================================"

python -m src.evaluation.run_all_evals --config configs/eval_config.yaml

echo ""
echo "============================================"
echo "Evaluation complete! Results in outputs/eval_results/"
echo "============================================"
