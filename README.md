# Temporal Predictors of Outcome

<p align="center">Measure how early a reasoning model internally commits to a correct answer during chain-of-thought generation.</p>

<p align="center"><b>Temporal Predictors of Outcome in Reasoning Language Models</b><br>
<a href="https://arxiv.org/abs/2511.14773">arXiv:2511.14773</a> &middot; <a href="paper.pdf">Paper PDF</a></p>

<p align="center"><img src="figs/qwen/Qwen__Qwen3-8B_baselines.png" width="800" alt="Qwen3-8B hidden-state probe ROC-AUC versus entropy and length baselines across reasoning prefix lengths"></p>

## Quickstart

Print the saved probe-vs-baseline ROC-AUC tables and rebuild the cached 3D PCA ellipse plots on CPU:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/get_started.py
```

Outputs are written to `.cache/reproduction/`. Add `--skip-plots` to print only the saved metrics without matplotlib.

## Layout

| Path | Contents |
|---|---|
| `src/probing/` | Data loading, generation, hidden-state extraction, probes, and baseline analysis |
| `src/plotting/` | Matplotlib helpers for probe curves and diagnostics |
| `scripts/` | `get_started.py`, `prepare_math.py`, `plot_pca_prefix_ellipses.py`, `plot_qwen_difficulty_hist.py` |
| `results/` | Saved probe metrics and baseline comparisons (`qwen/`, `llama/`) |
| `runs/` | Cached chain-of-thought generation logs (JSONL) |
| `figs/` | Paper figures |

## Reproduce from scratch (GPU)

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python scripts/prepare_math.py --out-train data/math_train.jsonl
```

Then run generation, prefix hidden-state extraction, and probe training with `probing.collection.build_probe_data`, `probing.probes.run_all_probes`, and `probing.analysis.analyze_baselines`. See `Dockerfile` for the containerized environment.
