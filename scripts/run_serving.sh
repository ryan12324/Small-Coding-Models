#!/bin/bash
set -e

echo "============================================"
echo "Starting vLLM server"
echo "============================================"

python -m src.serving.vllm_server --config configs/serve_config.yaml
