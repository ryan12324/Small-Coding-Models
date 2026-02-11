"""Quality filtering: deduplication, length checks, refusal removal."""

import json
import re
from pathlib import Path

import yaml

# Refusal / error patterns to remove
REFUSAL_PATTERNS = [
    re.compile(r"(?i)i cannot"),
    re.compile(r"(?i)i can't"),
    re.compile(r"(?i)i'm sorry"),
    re.compile(r"(?i)as an ai"),
    re.compile(r"(?i)as a language model"),
    re.compile(r"(?i)i apologize"),
    re.compile(r"(?i)i'm not able to"),
    re.compile(r"(?i)i am not able to"),
    re.compile(r"(?i)unfortunately,?\s+i"),
]


def estimate_tokens(text: str) -> int:
    """Rough token count estimate (words * 1.3)."""
    return int(len(text.split()) * 1.3)


def get_assistant_content(messages: list[dict]) -> str:
    """Extract the assistant's response from messages."""
    for msg in messages:
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return ""


def get_user_content(messages: list[dict]) -> str:
    """Extract the user's instruction from messages."""
    for msg in messages:
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def passes_length_filter(
    messages: list[dict],
    min_instruction_tokens: int = 10,
    min_response_tokens: int = 50,
    max_response_tokens: int = 4096,
) -> bool:
    """Check if the example passes length requirements."""
    instruction = get_user_content(messages)
    response = get_assistant_content(messages)

    inst_tokens = estimate_tokens(instruction)
    resp_tokens = estimate_tokens(response)

    if inst_tokens < min_instruction_tokens:
        return False
    if resp_tokens < min_response_tokens:
        return False
    if resp_tokens > max_response_tokens:
        return False
    return True


def passes_refusal_filter(messages: list[dict]) -> bool:
    """Check that the assistant response doesn't contain refusal patterns."""
    response = get_assistant_content(messages)
    # Only flag if refusal is in the first 200 chars (actual refusals start early)
    start = response[:200]
    return not any(p.search(start) for p in REFUSAL_PATTERNS)


def deduplicate_minhash(
    examples: list[dict],
    threshold: float = 0.85,
    num_perm: int = 128,
) -> list[dict]:
    """Remove near-duplicate examples using MinHash LSH.

    Deduplicates based on the assistant's response content.
    """
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        print("  Warning: datasketch not installed, skipping dedup")
        return examples

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    unique = []
    seen = 0
    dupes = 0

    for i, example in enumerate(examples):
        response = get_assistant_content(example["messages"])
        # Create MinHash from word shingles
        words = response.lower().split()
        if len(words) < 5:
            unique.append(example)
            continue

        m = MinHash(num_perm=num_perm)
        for w in words:
            m.update(w.encode("utf8"))

        key = f"doc_{i}"
        try:
            result = lsh.query(m)
            if len(result) == 0:
                lsh.insert(key, m)
                unique.append(example)
            else:
                dupes += 1
        except Exception:
            # LSH can occasionally fail on edge cases; keep the example
            unique.append(example)
        seen += 1

        if seen % 10000 == 0:
            print(f"    Dedup progress: {seen}/{len(examples)}, {dupes} duplicates found")

    print(f"  Deduplication: {len(examples)} -> {len(unique)} ({dupes} removed)")
    return unique


def quality_filter_file(
    input_path: str,
    output_path: str,
    min_instruction_tokens: int = 10,
    min_response_tokens: int = 50,
    max_response_tokens: int = 4096,
    dedup_threshold: float = 0.85,
    dedup_num_perm: int = 128,
) -> dict:
    """Apply all quality filters to a formatted JSONL file."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load all examples
    examples = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    total = len(examples)
    print(f"  Loaded {total} examples")

    # 1. Length filter
    examples = [
        e for e in examples
        if passes_length_filter(
            e["messages"], min_instruction_tokens, min_response_tokens, max_response_tokens
        )
    ]
    after_length = len(examples)
    print(f"  After length filter: {after_length} ({total - after_length} removed)")

    # 2. Refusal filter
    examples = [e for e in examples if passes_refusal_filter(e["messages"])]
    after_refusal = len(examples)
    print(f"  After refusal filter: {after_refusal} ({after_length - after_refusal} removed)")

    # 3. Deduplication
    examples = deduplicate_minhash(examples, dedup_threshold, dedup_num_perm)
    after_dedup = len(examples)

    # Write output
    with open(output_path, "w") as f:
        for example in examples:
            f.write(json.dumps(example) + "\n")

    stats = {
        "total": total,
        "after_length": after_length,
        "after_refusal": after_refusal,
        "after_dedup": after_dedup,
        "final": after_dedup,
    }
    return stats


def quality_filter_all(config_path: str = "configs/data_config.yaml"):
    """Apply quality filters to all formatted datasets."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    processed_dir = Path(config["output"]["processed_dir"])
    quality_config = config["quality"]

    all_stats = {}

    for name in config["datasets"]:
        input_path = processed_dir / f"{name}_formatted.jsonl"
        if not input_path.exists():
            print(f"  Skipping {name}: formatted file not found")
            continue

        output_path = processed_dir / f"{name}_quality.jsonl"
        print(f"\nQuality filtering: {name}")
        stats = quality_filter_file(
            str(input_path),
            str(output_path),
            min_instruction_tokens=quality_config["min_instruction_tokens"],
            min_response_tokens=quality_config["min_response_tokens"],
            max_response_tokens=quality_config["max_response_tokens"],
            dedup_threshold=quality_config["dedup_jaccard_threshold"],
            dedup_num_perm=quality_config["dedup_num_perm"],
        )
        all_stats[name] = stats

    total_final = sum(s["final"] for s in all_stats.values())
    print(f"\n{'='*60}")
    print(f"Total after quality filtering: {total_final}")
    print(f"{'='*60}")
    return all_stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Apply quality filters to formatted datasets")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    quality_filter_all(args.config)
