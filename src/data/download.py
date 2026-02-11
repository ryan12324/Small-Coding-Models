"""Download all datasets from HuggingFace Hub."""

import os
from pathlib import Path

import yaml
from datasets import load_dataset


def load_config(config_path: str = "configs/data_config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def download_all(config_path: str = "configs/data_config.yaml", output_dir: str | None = None):
    """Download all datasets specified in the config."""
    config = load_config(config_path)
    raw_dir = Path(output_dir or config["output"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    datasets_config = config["datasets"]
    downloaded = {}

    for name, ds_config in datasets_config.items():
        print(f"\n{'='*60}")
        print(f"Downloading: {name} ({ds_config['hf_id']})")
        print(f"{'='*60}")

        save_path = raw_dir / f"{name}.jsonl"

        if save_path.exists():
            print(f"  Already exists at {save_path}, skipping.")
            downloaded[name] = str(save_path)
            continue

        try:
            kwargs = {"split": ds_config.get("split", "train")}
            if "config" in ds_config:
                kwargs["name"] = ds_config["config"]

            ds = load_dataset(ds_config["hf_id"], **kwargs)
            ds.to_json(str(save_path))
            downloaded[name] = str(save_path)
            print(f"  Saved {len(ds)} examples to {save_path}")

        except Exception as e:
            print(f"  ERROR downloading {name}: {e}")
            print(f"  Skipping {name}...")
            continue

    print(f"\n{'='*60}")
    print(f"Download complete. {len(downloaded)}/{len(datasets_config)} datasets saved.")
    print(f"{'='*60}")
    return downloaded


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download datasets from HF Hub")
    parser.add_argument("--config", default="configs/data_config.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    download_all(args.config, args.output_dir)
