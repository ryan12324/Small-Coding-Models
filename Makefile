.PHONY: download filter format quality prepare train merge eval serve clean

# Data pipeline
download:
	python -m src.data.download --config configs/data_config.yaml

filter:
	python -m src.data.filter_frontend --config configs/data_config.yaml

format:
	python -m src.data.format_sft --config configs/data_config.yaml

quality:
	python -m src.data.quality_filter --config configs/data_config.yaml

merge-data:
	python -m src.data.merge_datasets --config configs/data_config.yaml

prepare: download filter format quality merge-data

# Training
train:
	python -m src.training.train_sft --config configs/train_config.yaml

merge:
	python -m src.training.merge_lora --config configs/train_config.yaml

# Evaluation
eval:
	python -m src.evaluation.run_all_evals --config configs/eval_config.yaml

# Serving
serve:
	python -m src.serving.vllm_server --config configs/serve_config.yaml

# Full pipeline
all: prepare train merge eval

# Clean generated data (keeps configs and source)
clean:
	rm -rf data/processed/ data/final/
	rm -rf outputs/checkpoints/ outputs/merged_model/ outputs/eval_results/
