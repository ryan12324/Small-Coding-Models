"""Filter datasets for React and frontend-related content."""

import json
import re
from pathlib import Path

import yaml

# React-specific signals (any 1 match = accept)
REACT_SIGNALS = [
    # Import patterns
    r"import\s+.*\s+from\s+['\"]react['\"]",
    r"import\s+.*\s+from\s+['\"]react-dom['\"]",
    r"import\s+.*\s+from\s+['\"]next[/'\"]",
    r"import\s+.*\s+from\s+['\"]@remix-run[/'\"]",
    r"import\s+.*\s+from\s+['\"]gatsby['\"]",
    r"import\s+.*\s+from\s+['\"]@tanstack",
    r"import\s+.*\s+from\s+['\"]react-router",
    # Hook patterns
    r"\buseState\b",
    r"\buseEffect\b",
    r"\buseContext\b",
    r"\buseMemo\b",
    r"\buseCallback\b",
    r"\buseRef\b",
    r"\buseReducer\b",
    r"\buseLayoutEffect\b",
    # JSX patterns
    r"<[A-Z][a-zA-Z]*[\s/>]",
    r"React\.createElement",
    r"React\.Fragment",
    r"export\s+default\s+function\s+\w+",
    # Keywords
    r"(?i)\breact\b",
    r"(?i)\bjsx\b",
    r"(?i)\btsx\b",
    r"(?i)\bnext\.?js\b",
    r"(?i)\bremix\b",
    r"(?i)\bgatsby\b",
    r"(?i)\btailwind\b",
    r"(?i)\bcss[\s\-]?module",
    r"(?i)\bstyled[\s\-]?component",
    r"(?i)\bcomponent\b",
]

# General frontend signals (need >=2 matches)
FRONTEND_SIGNALS = [
    r"(?i)\bhtml\b",
    r"(?i)\bcss\b",
    r"(?i)\bdom\b",
    r"(?i)\bjavascript\b",
    r"(?i)\btypescript\b",
    r"document\.(getElementById|querySelector|createElement)",
    r"addEventListener",
    r"(?i)\bresponsive\b",
    r"(?i)\baccessib(le|ility)\b",
    r"(?i)\bfrontend\b",
    r"(?i)\bweb\s*app\b",
    r"(?i)\bsingle[\s\-]page\b",
    r"(?i)\bSPA\b",
]

# Compile patterns once
_REACT_PATTERNS = [re.compile(p) for p in REACT_SIGNALS]
_FRONTEND_PATTERNS = [re.compile(p) for p in FRONTEND_SIGNALS]

# Frontend language tags for Level 1 filtering
FRONTEND_LANGUAGES = {"javascript", "typescript", "jsx", "tsx", "html", "css", "scss", "less"}


def count_react_signals(text: str) -> int:
    """Count how many React-specific signal patterns match in the text."""
    return sum(1 for p in _REACT_PATTERNS if p.search(text))


def count_frontend_signals(text: str) -> int:
    """Count how many general frontend signal patterns match in the text."""
    return sum(1 for p in _FRONTEND_PATTERNS if p.search(text))


def is_frontend_language(example: dict) -> bool:
    """Check if the example is tagged with a frontend language."""
    lang_fields = ["language", "lang", "programming_language"]
    for field in lang_fields:
        if field in example:
            val = str(example[field]).lower().strip()
            if val in FRONTEND_LANGUAGES:
                return True
    return False


def passes_frontend_filter(
    text: str,
    min_react_signals: int = 1,
    min_frontend_signals: int = 2,
) -> bool:
    """Check if text passes the React/frontend filter.

    Accepts if:
    - At least `min_react_signals` React-specific signals match, OR
    - At least `min_frontend_signals` general frontend signals match.
    """
    if count_react_signals(text) >= min_react_signals:
        return True
    if count_frontend_signals(text) >= min_frontend_signals:
        return True
    return False


def get_example_text(example: dict) -> str:
    """Extract all text content from an example for filtering."""
    text_fields = [
        "instruction", "input", "output", "response", "answer",
        "question", "problem", "solution", "content", "code",
        "old_contents", "new_contents", "subject", "message",
    ]
    parts = []
    for field in text_fields:
        if field in example and example[field]:
            parts.append(str(example[field]))

    # Handle nested messages (ChatML format)
    if "messages" in example and isinstance(example["messages"], list):
        for msg in example["messages"]:
            if isinstance(msg, dict) and "content" in msg:
                parts.append(str(msg["content"]))

    return "\n".join(parts)


def filter_dataset_file(
    input_path: str,
    output_path: str,
    filter_level: str = "frontend",
    min_react_signals: int = 1,
    min_frontend_signals: int = 2,
) -> dict:
    """Filter a JSONL dataset file for frontend content.

    Args:
        input_path: Path to input JSONL file.
        output_path: Path to write filtered JSONL file.
        filter_level: One of "none", "frontend", "react_signals".
        min_react_signals: Min React signal matches to accept.
        min_frontend_signals: Min general frontend signal matches to accept.

    Returns:
        Stats dict with total, kept, and dropped counts.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    kept = 0

    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            example = json.loads(line)

            if filter_level == "none":
                fout.write(line + "\n")
                kept += 1
                continue

            text = get_example_text(example)

            if filter_level == "react_signals":
                # Stricter: require React signals specifically
                if count_react_signals(text) >= min_react_signals:
                    fout.write(line + "\n")
                    kept += 1
            else:
                # "frontend": accept React OR general frontend signals
                if passes_frontend_filter(text, min_react_signals, min_frontend_signals):
                    fout.write(line + "\n")
                    kept += 1

    stats = {"total": total, "kept": kept, "dropped": total - kept}
    print(f"  {input_path.name}: {kept}/{total} kept ({100*kept/max(total,1):.1f}%)")
    return stats


def filter_all(config_path: str = "configs/data_config.yaml"):
    """Filter all downloaded datasets according to config."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["output"]["raw_dir"])
    processed_dir = Path(config["output"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    filter_config = config["filtering"]
    all_stats = {}

    for name, ds_config in config["datasets"].items():
        input_path = raw_dir / f"{name}.jsonl"
        if not input_path.exists():
            print(f"  Skipping {name}: raw file not found")
            continue

        output_path = processed_dir / f"{name}_filtered.jsonl"
        print(f"\nFiltering: {name}")
        stats = filter_dataset_file(
            str(input_path),
            str(output_path),
            filter_level=ds_config.get("filter_level", "frontend"),
            min_react_signals=filter_config.get("min_react_signals", 1),
            min_frontend_signals=filter_config.get("min_frontend_signals", 2),
        )
        all_stats[name] = stats

    print(f"\n{'='*60}")
    total_kept = sum(s["kept"] for s in all_stats.values())
    total_total = sum(s["total"] for s in all_stats.values())
    print(f"Total: {total_kept}/{total_total} examples kept")
    print(f"{'='*60}")
    return all_stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Filter datasets for React/frontend content")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    filter_all(args.config)
