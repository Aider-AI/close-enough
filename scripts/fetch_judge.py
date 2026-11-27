"""Download a judge: an open causal language model from Hugging Face, into data/models/NAME.

  uv run python scripts/fetch_judge.py Qwen/Qwen3-0.6B-Base [--use]
--use points models/judge at it, which makes it the default judge of kb/decoder.py.
Tested judges (Apache-2.0): HuggingFaceTB/SmolLM2-360M, Qwen/Qwen3-0.6B-Base, Qwen/Qwen3-1.7B-Base,
HuggingFaceTB/SmolLM2-1.7B, Qwen/Qwen3-4B-Base. Only weights, config and tokenizer files are fetched.
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
KEEP = ["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json", "tokenizer*",
        "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--use", action="store_true", help="make it the default judge (models/judge)")
    a = ap.parse_args()
    dest = ROOT / "data" / "models" / a.repo.split("/")[1].lower()
    snapshot_download(a.repo, local_dir=dest, allow_patterns=KEEP)
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e9
    print(f"{a.repo} -> {dest} ({size:.2f} GB)")
    if a.use:
        link = ROOT / "models" / "judge"
        link.parent.mkdir(exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / "data" / "models" / dest.name)
        print(f"models/judge -> {dest.name}")


if __name__ == "__main__":
    main()
