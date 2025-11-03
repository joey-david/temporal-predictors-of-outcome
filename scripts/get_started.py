"""Getting started: inspect saved probe metrics and rebuild cached PCA plots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = (
    (
        "Qwen3-8B",
        ROOT / "results/qwen/Qwen__Qwen3-8B_baselines_per_t.json",
        ROOT / "results/qwen/Qwen__Qwen3-8B_probe_details.json",
        "qwen3_8b_pca_prefix_ellipses.png",
    ),
    (
        "Llama-3.1-8B-Instruct",
        ROOT / "results/llama/meta-llama__Llama-3.1-8B-Instruct_baselines_per_t.json",
        ROOT / "results/llama/meta-llama__Llama-3.1-8B-Instruct_probe_details.json",
        "llama31_8b_pca_prefix_ellipses.png",
    ),
)


def print_summary() -> None:
    print("Saved probe vs. baseline ROC-AUC (from results/):\n")
    for name, baselines_path, _, _ in MODELS:
        data = json.loads(baselines_path.read_text())
        print(f"  {name}")
        print(f"  {'t':>5}  {'probe':>7}  {'entropy':>7}  {'length':>7}")
        for step in sorted(data, key=int):
            row = data[step]
            print(
                f"  {step:>5}  {row['hidden_state_auc']:>7.3f}  "
                f"{row['entropy_auc']:>7.3f}  {row['length_auc']:>7.3f}"
            )
        print()


def rebuild_pca_plots(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    script = ROOT / "scripts/plot_pca_prefix_ellipses.py"
    for name, _, details_path, filename in MODELS:
        out_path = out_dir / filename
        cmd = [
            sys.executable, str(script),
            "--input", str(details_path),
            "--output", str(out_path),
        ]
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit(result.returncode)
        print(f"Wrote {name} PCA ellipse plot: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".cache/reproduction",
        help="output directory for rebuilt plots (default: .cache/reproduction)",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="only print the saved metric summary (no matplotlib needed)",
    )
    args = parser.parse_args()

    print_summary()
    if not args.skip_plots:
        rebuild_pca_plots(args.out.resolve())


if __name__ == "__main__":
    main()
