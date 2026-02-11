"""Convert filtered datasets into unified SFT chat format."""

import json
from pathlib import Path

import yaml

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert React and frontend developer. You write clean, "
    "modern, production-ready code using React, TypeScript, and related "
    "frontend technologies. You follow best practices including proper "
    "component structure, hooks usage, accessibility, and responsive design."
)


def make_messages(
    instruction: str,
    response: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict]:
    """Create a standard chat messages list."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction.strip()})
    messages.append({"role": "assistant", "content": response.strip()})
    return messages


# ---- Format converters for each dataset type ----


def format_chatml(example: dict, system_prompt: str) -> list[dict] | None:
    """Format ChatML-style datasets (react-code-instructions)."""
    if "messages" in example and isinstance(example["messages"], list):
        messages = []
        has_system = False
        for msg in example["messages"]:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                has_system = True
                messages.append({"role": "system", "content": system_prompt})
            elif role in ("user", "assistant"):
                messages.append({"role": role, "content": content.strip()})

        if not has_system:
            messages.insert(0, {"role": "system", "content": system_prompt})

        # Validate: need at least user + assistant
        roles = [m["role"] for m in messages]
        if "user" in roles and "assistant" in roles:
            return messages
    return None


def format_problem_solution(example: dict, system_prompt: str) -> list[dict] | None:
    """Format Magicoder OSS-Instruct (problem/solution)."""
    problem = example.get("problem", "")
    solution = example.get("solution", "")
    if problem and solution:
        return make_messages(problem, solution, system_prompt)
    return None


def format_instruction_output(example: dict, system_prompt: str) -> list[dict] | None:
    """Format Evol-Instruct / Magicoder-Evol (instruction/output)."""
    instruction = example.get("instruction", "")
    output = example.get("output", "")
    if instruction and output:
        return make_messages(instruction, output, system_prompt)
    return None


def format_question_answer(example: dict, system_prompt: str) -> list[dict] | None:
    """Format Glaive Code Assistant (question/answer)."""
    question = example.get("question", "")
    answer = example.get("answer", "")
    if question and answer:
        return make_messages(question, answer, system_prompt)
    return None


def format_instruction_input_output(example: dict, system_prompt: str) -> list[dict] | None:
    """Format CodeAlpaca (instruction/input/output)."""
    instruction = example.get("instruction", "")
    inp = example.get("input", "")
    output = example.get("output", "")
    if instruction and output:
        if inp:
            instruction = f"{instruction}\n\nInput:\n{inp}"
        return make_messages(instruction, output, system_prompt)
    return None


def format_instruction_response(example: dict, system_prompt: str) -> list[dict] | None:
    """Format instruction/response style datasets."""
    instruction = example.get("instruction", "")
    response = example.get("response", "") or example.get("output", "")
    if instruction and response:
        return make_messages(instruction, response, system_prompt)
    return None


def format_commitpack(example: dict, system_prompt: str) -> list[dict] | None:
    """Format CommitPack (old_contents/new_contents/subject)."""
    old_contents = example.get("old_contents", "")
    new_contents = example.get("new_contents", "")
    subject = example.get("subject", "")

    if not new_contents or not subject:
        return None

    if old_contents:
        instruction = (
            f"Given the following code:\n\n```\n{old_contents}\n```\n\n"
            f"Apply this change: {subject}"
        )
    else:
        instruction = subject

    return make_messages(instruction, new_contents, system_prompt)


FORMAT_HANDLERS = {
    "chatml": format_chatml,
    "problem_solution": format_problem_solution,
    "instruction_output": format_instruction_output,
    "question_answer": format_question_answer,
    "instruction_input_output": format_instruction_input_output,
    "instruction_response": format_instruction_response,
    "commitpack": format_commitpack,
}


def format_dataset_file(
    input_path: str,
    output_path: str,
    fmt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict:
    """Format a filtered JSONL file into unified SFT chat format.

    Returns:
        Stats dict with total, formatted, and skipped counts.
    """
    handler = FORMAT_HANDLERS.get(fmt)
    if handler is None:
        raise ValueError(f"Unknown format: {fmt}. Available: {list(FORMAT_HANDLERS.keys())}")

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    formatted = 0

    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            example = json.loads(line)
            messages = handler(example, system_prompt)

            if messages is not None:
                fout.write(json.dumps({"messages": messages}) + "\n")
                formatted += 1

    stats = {"total": total, "formatted": formatted, "skipped": total - formatted}
    print(f"  {input_path.name}: {formatted}/{total} formatted")
    return stats


def format_all(config_path: str = "configs/data_config.yaml"):
    """Format all filtered datasets into unified SFT format."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    processed_dir = Path(config["output"]["processed_dir"])

    # Load system prompt from train config if available
    system_prompt = DEFAULT_SYSTEM_PROMPT
    train_config_path = Path("configs/train_config.yaml")
    if train_config_path.exists():
        with open(train_config_path) as f:
            train_config = yaml.safe_load(f)
            system_prompt = train_config.get("system_prompt", system_prompt)

    all_stats = {}

    for name, ds_config in config["datasets"].items():
        input_path = processed_dir / f"{name}_filtered.jsonl"
        if not input_path.exists():
            print(f"  Skipping {name}: filtered file not found")
            continue

        output_path = processed_dir / f"{name}_formatted.jsonl"
        fmt = ds_config.get("format", "instruction_output")

        print(f"\nFormatting: {name} (format={fmt})")
        stats = format_dataset_file(str(input_path), str(output_path), fmt, system_prompt)
        all_stats[name] = stats

    total_formatted = sum(s["formatted"] for s in all_stats.values())
    print(f"\n{'='*60}")
    print(f"Total formatted examples: {total_formatted}")
    print(f"{'='*60}")
    return all_stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Format filtered datasets into SFT format")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    format_all(args.config)
