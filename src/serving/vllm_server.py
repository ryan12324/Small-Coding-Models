"""Launch vLLM OpenAI-compatible server for the fine-tuned model."""

import subprocess
import sys

import yaml


def launch(config_path: str = "configs/serve_config.yaml"):
    """Launch the vLLM OpenAI-compatible API server."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", config["model_path"],
        "--host", config.get("host", "0.0.0.0"),
        "--port", str(config.get("port", 8000)),
        "--tensor-parallel-size", str(config.get("tensor_parallel_size", 1)),
        "--max-model-len", str(config.get("max_model_len", 4096)),
        "--gpu-memory-utilization", str(config.get("gpu_memory_utilization", 0.90)),
        "--dtype", config.get("dtype", "float16"),
    ]

    print(f"Starting vLLM server...")
    print(f"  Model: {config['model_path']}")
    print(f"  Endpoint: http://{config.get('host', '0.0.0.0')}:{config.get('port', 8000)}")
    print(f"  Command: {' '.join(cmd)}")
    print()

    subprocess.run(cmd)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Launch vLLM server")
    parser.add_argument("--config", default="configs/serve_config.yaml")
    args = parser.parse_args()

    launch(args.config)
