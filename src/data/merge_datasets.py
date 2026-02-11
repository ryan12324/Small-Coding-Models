"""Merge all quality-filtered datasets, shuffle, and create train/val splits."""

import json
import random
import re
from pathlib import Path

import yaml

# Heuristic task-type classification based on instruction content
TASK_PATTERNS = {
    "component_generation": re.compile(
        r"(?i)(create|build|make|generate|write|implement)\s.*(component|page|app|widget|form|modal|navbar|sidebar|card|button|table|list|dashboard)"
    ),
    "bug_fix": re.compile(
        r"(?i)(fix|debug|error|bug|issue|broken|doesn'?t work|not working|fails)"
    ),
    "code_review": re.compile(
        r"(?i)(review|improve|refactor|optimize|clean|simplify|better|enhance)"
    ),
    "full_stack": re.compile(
        r"(?i)(api|backend|full[\s-]?stack|database|server|endpoint|fetch|axios|graphql|rest)"
    ),
}


def classify_task(messages: list[dict]) -> str:
    """Classify the task type based on the user instruction."""
    instruction = ""
    for msg in messages:
        if msg.get("role") == "user":
            instruction = msg.get("content", "")
            break

    for task_type, pattern in TASK_PATTERNS.items():
        if pattern.search(instruction):
            return task_type
    return "general_frontend"


def merge_and_split(config_path: str = "configs/data_config.yaml"):
    """Merge all quality-filtered datasets and create stratified train/val splits."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    processed_dir = Path(config["output"]["processed_dir"])
    final_dir = Path(config["output"]["final_dir"])
    final_dir.mkdir(parents=True, exist_ok=True)

    val_ratio = config["output"]["val_ratio"]
    seed = config["output"]["seed"]

    # Collect all quality-filtered examples
    all_examples = []
    source_counts = {}

    for name in config["datasets"]:
        quality_path = processed_dir / f"{name}_quality.jsonl"
        if not quality_path.exists():
            print(f"  Skipping {name}: quality file not found")
            continue

        count = 0
        with open(quality_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    example = json.loads(line)
                    example["_source"] = name
                    example["_task_type"] = classify_task(example["messages"])
                    all_examples.append(example)
                    count += 1

        source_counts[name] = count
        print(f"  {name}: {count} examples")

    print(f"\nTotal examples: {len(all_examples)}")

    # Print task type distribution
    task_counts = {}
    for ex in all_examples:
        t = ex["_task_type"]
        task_counts[t] = task_counts.get(t, 0) + 1
    print("\nTask type distribution:")
    for t, c in sorted(task_counts.items(), key=lambda x: -x[1]):
        print(f"  {t}: {c} ({100*c/len(all_examples):.1f}%)")

    # Shuffle
    random.seed(seed)
    random.shuffle(all_examples)

    # Stratified split by task type
    train_examples = []
    val_examples = []

    # Group by task type
    by_type = {}
    for ex in all_examples:
        t = ex["_task_type"]
        by_type.setdefault(t, []).append(ex)

    for task_type, examples in by_type.items():
        n_val = max(1, int(len(examples) * val_ratio))
        val_examples.extend(examples[:n_val])
        train_examples.extend(examples[n_val:])

    # Shuffle again after split
    random.shuffle(train_examples)
    random.shuffle(val_examples)

    # Remove internal metadata before saving
    def clean_example(ex):
        return {"messages": ex["messages"]}

    # Save
    train_path = Path(config["output"]["train_file"])
    val_path = Path(config["output"]["val_file"])
    train_path.parent.mkdir(parents=True, exist_ok=True)

    with open(train_path, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(clean_example(ex)) + "\n")

    with open(val_path, "w") as f:
        for ex in val_examples:
            f.write(json.dumps(clean_example(ex)) + "\n")

    print(f"\n{'='*60}")
    print(f"Train: {len(train_examples)} examples -> {train_path}")
    print(f"Val:   {len(val_examples)} examples -> {val_path}")
    print(f"{'='*60}")

    return {
        "train": len(train_examples),
        "val": len(val_examples),
        "source_counts": source_counts,
        "task_counts": task_counts,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Merge datasets and create train/val splits")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    merge_and_split(args.config)
