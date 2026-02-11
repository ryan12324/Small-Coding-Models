"""Orchestrate all evaluation benchmarks and produce a unified report."""

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml


def run_all(config_path: str = "configs/eval_config.yaml", model_path: str | None = None):
    """Run all enabled evaluation benchmarks and produce a report.

    Args:
        config_path: Path to eval config.
        model_path: Override model path from config.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model = model_path or config["model_path"]
    results_dir = config.get("results_dir", "outputs/eval_results")

    report = {
        "model": model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmarks": {},
    }

    benchmarks = config.get("benchmarks", {})

    # HumanEval JavaScript
    if benchmarks.get("humaneval_js", {}).get("enabled", False):
        print("\n" + "=" * 60)
        print("Running: HumanEval JavaScript")
        print("=" * 60)
        from src.evaluation.eval_humaneval import evaluate as eval_humaneval

        bench_cfg = benchmarks["humaneval_js"]
        result = eval_humaneval(
            model_path=model,
            language="javascript",
            num_samples=bench_cfg.get("num_samples", 20),
            temperature_greedy=bench_cfg.get("temperature_greedy", 0.2),
            temperature_sampling=bench_cfg.get("temperature_sampling", 0.8),
            max_tokens=bench_cfg.get("max_tokens", 1024),
            results_dir=results_dir,
        )
        report["benchmarks"]["humaneval_js"] = result

    # HumanEval TypeScript
    if benchmarks.get("humaneval_ts", {}).get("enabled", False):
        print("\n" + "=" * 60)
        print("Running: HumanEval TypeScript")
        print("=" * 60)
        from src.evaluation.eval_humaneval import evaluate as eval_humaneval

        bench_cfg = benchmarks["humaneval_ts"]
        result = eval_humaneval(
            model_path=model,
            language="typescript",
            num_samples=bench_cfg.get("num_samples", 20),
            temperature_greedy=bench_cfg.get("temperature_greedy", 0.2),
            temperature_sampling=bench_cfg.get("temperature_sampling", 0.8),
            max_tokens=bench_cfg.get("max_tokens", 1024),
            results_dir=results_dir,
        )
        report["benchmarks"]["humaneval_ts"] = result

    # Custom React benchmark
    if benchmarks.get("custom_react", {}).get("enabled", False):
        print("\n" + "=" * 60)
        print("Running: Custom React Benchmark (50 tasks)")
        print("=" * 60)
        from src.evaluation.eval_react import evaluate as eval_react

        bench_cfg = benchmarks["custom_react"]
        result = eval_react(
            model_path=model,
            temperature=bench_cfg.get("temperature", 0.2),
            max_tokens=bench_cfg.get("max_tokens", 2048),
            results_dir=results_dir,
        )
        report["benchmarks"]["custom_react"] = {
            "overall_pass_rate": result["overall_pass_rate"],
            "by_category": result["by_category"],
        }

    # Save unified report
    report_path = Path(results_dir) / "full_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Time:  {report['timestamp']}")
    print()
    for bench_name, bench_result in report["benchmarks"].items():
        print(f"  {bench_name}:")
        for k, v in bench_result.items():
            if isinstance(v, (int, float)):
                print(f"    {k}: {v}")
    print(f"\nFull report saved to: {report_path}")

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run all evaluations")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()

    run_all(args.config, args.model_path)
