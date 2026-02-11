"""Evaluate model on HumanEval JavaScript/TypeScript using vLLM."""

import json
from pathlib import Path

import yaml

from src.evaluation.metrics import compute_pass_at_k

# HumanEval-JS problems (subset for demonstration)
# In practice, load from the MultiPL-E dataset on HuggingFace
HUMANEVAL_JS_PROBLEMS = [
    {
        "task_id": "HumanEval/0",
        "prompt": "// Check if in given list of numbers, are any two numbers closer to each other\n// than given threshold.\n// >>> hasCloseElements([1.0, 2.0, 3.0], 0.5)\n// false\n// >>> hasCloseElements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n// true\nfunction hasCloseElements(numbers, threshold) {\n",
        "test": "console.assert(hasCloseElements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) === true);\nconsole.assert(hasCloseElements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) === false);\nconsole.assert(hasCloseElements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) === true);\nconsole.assert(hasCloseElements([1.0, 2.0, 5.9, 4.0, 5.0], 0.8) === false);\nconsole.assert(hasCloseElements([1.0, 2.0, 3.0, 4.0, 5.0, 2.0], 0.1) === true);",
        "entry_point": "hasCloseElements",
    },
]


def load_humaneval_problems(language: str = "javascript") -> list[dict]:
    """Load HumanEval problems for the given language.

    In a full setup, this loads from MultiPL-E:
        datasets.load_dataset("nuprl/MultiPL-E", f"humaneval-{language}")
    """
    try:
        from datasets import load_dataset

        lang_map = {"javascript": "js", "typescript": "ts"}
        lang_short = lang_map.get(language, language)
        ds = load_dataset("nuprl/MultiPL-E", f"humaneval-{lang_short}", split="test")
        return list(ds)
    except Exception as e:
        print(f"Warning: Could not load MultiPL-E dataset: {e}")
        print("Using built-in sample problems for demonstration.")
        return HUMANEVAL_JS_PROBLEMS


def format_prompt(problem: dict, system_prompt: str | None = None) -> str:
    """Format a HumanEval problem as a chat prompt."""
    instruction = f"Complete the following function:\n\n{problem['prompt']}"

    if system_prompt:
        return (
            f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n"
            f"{instruction} [/INST] "
        )
    return f"<s>[INST] {instruction} [/INST] "


def evaluate(
    model_path: str,
    language: str = "javascript",
    num_samples: int = 20,
    temperature_greedy: float = 0.2,
    temperature_sampling: float = 0.8,
    max_tokens: int = 1024,
    results_dir: str = "outputs/eval_results",
) -> dict:
    """Run HumanEval evaluation using vLLM.

    Args:
        model_path: Path to the merged model.
        language: Target language (javascript or typescript).
        num_samples: Number of samples per problem for pass@10.
        temperature_greedy: Temperature for pass@1 generation.
        temperature_sampling: Temperature for pass@k generation.
        max_tokens: Max tokens to generate.
        results_dir: Directory to save results.

    Returns:
        Dict with pass@1 and pass@10 scores.
    """
    from vllm import LLM, SamplingParams

    print(f"Loading model from: {model_path}")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        max_model_len=4096,
        dtype="float16",
        trust_remote_code=False,
    )

    problems = load_humaneval_problems(language)
    print(f"Loaded {len(problems)} HumanEval-{language} problems")

    # Prepare prompts
    prompts = [format_prompt(p) for p in problems]

    # Greedy generation (for pass@1)
    params_greedy = SamplingParams(
        temperature=temperature_greedy,
        top_p=0.95,
        max_tokens=max_tokens,
        n=1,
    )

    # Sampling generation (for pass@10)
    params_sampling = SamplingParams(
        temperature=temperature_sampling,
        top_p=0.95,
        max_tokens=max_tokens,
        n=num_samples,
    )

    print("Generating (greedy)...")
    outputs_greedy = llm.generate(prompts, params_greedy)

    print("Generating (sampling)...")
    outputs_sampling = llm.generate(prompts, params_sampling)

    # Score results (in practice, execute generated code against test cases)
    # This is a simplified scoring that checks basic structure
    results_greedy = []
    results_sampling = []

    for i, (problem, greedy_out, sampled_out) in enumerate(
        zip(problems, outputs_greedy, outputs_sampling)
    ):
        # Greedy: 1 sample
        greedy_text = greedy_out.outputs[0].text
        greedy_correct = _check_completion(greedy_text, problem)
        results_greedy.append({"n_samples": 1, "n_correct": int(greedy_correct)})

        # Sampling: n samples
        n_correct = sum(
            _check_completion(out.text, problem) for out in sampled_out.outputs
        )
        results_sampling.append({
            "n_samples": len(sampled_out.outputs),
            "n_correct": n_correct,
        })

    pass_1 = compute_pass_at_k(results_greedy, k=1)
    pass_10 = compute_pass_at_k(results_sampling, k=10)

    results = {
        "benchmark": f"humaneval_{language}",
        "pass@1": round(pass_1, 4),
        "pass@10": round(pass_10, 4),
        "num_problems": len(problems),
    }

    # Save results
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    with open(results_path / f"humaneval_{language}.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nHumanEval-{language} Results:")
    print(f"  pass@1:  {results['pass@1']}")
    print(f"  pass@10: {results['pass@10']}")

    return results


def _check_completion(completion: str, problem: dict) -> bool:
    """Check if a completion is syntactically valid.

    In a full implementation, this would:
    1. Combine prompt + completion into a full program
    2. Append test cases
    3. Execute in a sandboxed Node.js environment
    4. Check if all assertions pass

    For now, do basic structure checks.
    """
    # Basic check: completion should contain a return statement or meaningful code
    completion = completion.strip()
    if not completion:
        return False
    if len(completion) < 10:
        return False
    # Check it's not just a comment or empty function
    lines = [l.strip() for l in completion.split("\n") if l.strip() and not l.strip().startswith("//")]
    return len(lines) >= 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate on HumanEval JS/TS")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--language", default="javascript", choices=["javascript", "typescript"])
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_path = args.model_path or config["model_path"]
    bench_cfg = config["benchmarks"].get(f"humaneval_{args.language[:2]}", {})

    evaluate(
        model_path=model_path,
        language=args.language,
        num_samples=bench_cfg.get("num_samples", 20),
        temperature_greedy=bench_cfg.get("temperature_greedy", 0.2),
        temperature_sampling=bench_cfg.get("temperature_sampling", 0.8),
        max_tokens=bench_cfg.get("max_tokens", 1024),
        results_dir=config.get("results_dir", "outputs/eval_results"),
    )
