"""QLoRA SFT training for CodeLlama 7B on React/frontend data."""

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# Llama 2 instruct chat template for CodeLlama base model
LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set loop_messages = messages[1:] %}"
    "{% set system_message = messages[0]['content'] %}"
    "{% else %}"
    "{% set loop_messages = messages %}"
    "{% set system_message = false %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
    "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant') }}"
    "{% endif %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{{ '<s>[INST] <<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] + ' [/INST] ' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ '<s>[INST] ' + message['content'] + ' [/INST] ' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + '</s>' }}"
    "{% endif %}"
    "{% endfor %}"
)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def detect_gpu_tier() -> str:
    """Detect GPU and return 't4' or 'a100' tier for auto-configuration."""
    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0).lower()
    vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
    if "a100" in name or vram > 40:
        return "a100"
    return "t4"


def train(config_path: str = "configs/train_config.yaml"):
    """Run QLoRA SFT training."""
    config = load_config(config_path)
    gpu_tier = detect_gpu_tier()
    print(f"Detected GPU tier: {gpu_tier}")

    # Auto-adjust for GPU tier
    if gpu_tier == "a100":
        batch_size = 4
        grad_accum = 4
        max_seq_length = 4096
    else:  # t4 or other
        batch_size = 2
        grad_accum = 8
        max_seq_length = 2048

    # Override with config if specified
    training_cfg = config["training"]
    batch_size = training_cfg.get("per_device_train_batch_size", batch_size)
    grad_accum = training_cfg.get("gradient_accumulation_steps", grad_accum)
    max_seq_length = training_cfg.get("max_seq_length", max_seq_length)

    print(f"Training config: batch={batch_size}, grad_accum={grad_accum}, "
          f"seq_len={max_seq_length}, effective_batch={batch_size * grad_accum}")

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"],
        padding_side="right",
        add_eos_token=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE

    # 2. Quantization config (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config["quantization"]["load_in_4bit"],
        bnb_4bit_quant_type=config["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, config["quantization"]["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=config["quantization"]["bnb_4bit_use_double_quant"],
    )

    # 3. Load model
    # Use flash attention 2 on A100, eager on T4
    attn_impl = "flash_attention_2" if gpu_tier == "a100" else "eager"
    print(f"Loading model with attention: {attn_impl}")

    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation=attn_impl,
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    # 4. LoRA config
    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )

    # 5. Load datasets
    train_ds = load_dataset(
        "json", data_files=config["data"]["train_file"], split="train"
    )
    val_ds = load_dataset(
        "json", data_files=config["data"]["val_file"], split="train"
    )
    print(f"Train: {len(train_ds)} examples, Val: {len(val_ds)} examples")

    # 6. Formatting function
    def formatting_func(example):
        return tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )

    # 7. SFT Config
    sft_config = SFTConfig(
        output_dir=config["output_dir"],
        num_train_epochs=training_cfg["num_train_epochs"],
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=training_cfg.get("per_device_eval_batch_size", batch_size),
        gradient_accumulation_steps=grad_accum,
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        warmup_ratio=training_cfg["warmup_ratio"],
        lr_scheduler_type=training_cfg["lr_scheduler_type"],
        max_grad_norm=training_cfg["max_grad_norm"],
        optim=training_cfg["optim"],
        bf16=training_cfg["bf16"],
        logging_steps=training_cfg["logging_steps"],
        eval_strategy=training_cfg["eval_strategy"],
        eval_steps=training_cfg["eval_steps"],
        save_strategy=training_cfg["save_strategy"],
        save_steps=training_cfg["save_steps"],
        save_total_limit=training_cfg["save_total_limit"],
        max_seq_length=max_seq_length,
        packing=training_cfg["packing"],
        report_to=training_cfg.get("report_to", "none"),
        run_name=training_cfg.get("run_name", "codellama-7b-react-sft"),
        gradient_checkpointing=training_cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # 8. Trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        formatting_func=formatting_func,
    )

    # 9. Train
    print("\nStarting training...")
    trainer.train()

    # 10. Save final adapter + tokenizer
    trainer.save_model()
    tokenizer.save_pretrained(config["output_dir"])
    print(f"\nTraining complete. Adapter saved to {config['output_dir']}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run QLoRA SFT training")
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()

    train(args.config)
