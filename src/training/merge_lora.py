"""Merge LoRA adapters into the base model and save."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_and_save(
    base_model_id: str,
    adapter_path: str,
    output_dir: str,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
):
    """Merge LoRA adapters into base model and save the result.

    Args:
        base_model_id: HF model ID for the base model.
        adapter_path: Path to the trained LoRA adapter.
        output_dir: Directory to save the merged model.
        push_to_hub: Whether to push to HuggingFace Hub.
        hub_model_id: Hub model ID (required if push_to_hub=True).
    """
    print(f"Loading base model: {base_model_id}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print(f"Loading LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {output_dir}")
    model.save_pretrained(output_dir)

    # Save tokenizer (includes our custom chat template)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.save_pretrained(output_dir)

    if push_to_hub and hub_model_id:
        print(f"Pushing to hub: {hub_model_id}")
        model.push_to_hub(hub_model_id)
        tokenizer.push_to_hub(hub_model_id)

    print("Merge complete.")


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Merge LoRA adapters into base model")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--adapter-path", default=None, help="Override adapter path")
    parser.add_argument("--output-dir", default=None, help="Override output dir")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    merge_and_save(
        base_model_id=config["base_model"],
        adapter_path=args.adapter_path or config["output_dir"],
        output_dir=args.output_dir or config["merged_model_dir"],
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )
