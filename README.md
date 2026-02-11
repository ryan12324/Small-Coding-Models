# Small Coding Models: React/Frontend Specialist

Distill a large language model into **CodeLlama 7B** specialized for React and frontend coding using QLoRA SFT on curated open-source datasets.

## Quick Start (Google Colab)

Open `notebooks/distill_react_model.ipynb` in Google Colab and run all cells. Works on free-tier T4 GPU (16GB) with QLoRA.

## Pipeline Overview

```
Download Datasets → Filter React/Frontend → Format SFT → Quality Filter → Train (QLoRA) → Merge LoRA → Evaluate → Serve
```

## Local Usage

```bash
# Install dependencies
pip install -e .

# Run full pipeline
make download   # Download datasets from HF Hub
make prepare    # Filter, format, deduplicate, split
make train      # QLoRA SFT on CodeLlama 7B
make merge      # Merge LoRA adapters into base model
make eval       # Evaluate on HumanEval-JS/TS + React benchmarks
make serve      # Launch vLLM server
```

## Key Specs

| Component | Choice |
|-----------|--------|
| Base model | `codellama/CodeLlama-7b-hf` |
| Method | QLoRA SFT (r=32, 4-bit NF4) |
| Training framework | HuggingFace TRL `SFTTrainer` |
| Inference/serving | vLLM |
| Data | Open-source only (Magicoder, Evol-Instruct, CommitPack, react-code-instructions, etc.) |
| Target tasks | Component generation, hooks, state management, bug fixing, code review |

## Project Structure

```
├── configs/           # YAML configs for data, training, eval, serving
├── src/
│   ├── data/          # Download, filter, format, quality check, merge
│   ├── training/      # QLoRA SFT training + LoRA merge
│   ├── evaluation/    # HumanEval JS/TS, custom React benchmark, metrics
│   └── serving/       # vLLM server + client example
├── notebooks/         # Colab notebook for end-to-end execution
├── scripts/           # Shell scripts for each pipeline stage
└── tests/             # Unit tests for data pipeline
```
