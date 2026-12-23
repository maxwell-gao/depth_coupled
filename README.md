# Depth-Coupled Autoresearch

This project tests two hypotheses on decoder-only language models.

- **H1:** Layer readout error statistics predict the spectral structure of layer-wise function updates.
- **H2:** A depth-aware step allocator reduces held-out NLL per *total* GPU time and estimated FLOPs, after its probe cost is included.

The readout error is a **proxy**. It is not a set of independent ensemble errors. A link between H1 and the `1/L` law is a hypothesis, not a result.

## Start

Install Python 3.11 and PyTorch with CUDA. Install the other packages:

```bash
pip install -e '.[dev]'
```

Run checks without a GPU:

```bash
pytest -q
python scripts/make_data.py --out data/train.bin --tokens 1500000 --vocab 1024 --seed 0
```

Start a four-GPU baseline:

```bash
bash scripts/run_4gpu.sh
```

Use a held-out validation token file that does not share sequences with training. The default synthetic data tests the software only. It does **not** test the scientific hypotheses. For natural-text studies, prepare token-ID files with `scripts/tokenize_text.py` or use your own tokenized `.bin` files. See `docs/PROTOCOL.md` and `docs/AGENT.md` before research runs.

A single GPU probe runs on a saved training checkpoint:

```bash
python scripts/probe.py --checkpoint results/baseline/last.pt --train-tokens data/train.bin --tokens data/val.bin --out results/probe.json
```

The probe uses centered logit-lens error features and **directional finite differences** of candidate layer updates. It measures a directional Jacobian Gram matrix. It does not estimate a full parameter Jacobian spectrum.

The repository also retains this legacy optimizer prototype command. It was not used for a scientific H2 result:

```bash
MODE=adaptive RUN_DIR=results/adaptive bash scripts/run_4gpu.sh
```

Run the `constant` and `diagonal` controls as well. Use the same seed, tokens, checkpoint, and schedule for paired comparisons. Final claims require independent seeds.

## Limits

The pilot allocator is a **diagonal** layer-step controller. It can test an optimization gain. It cannot prove that full cross-layer coupling is useful. A positive H2 claim about a depth-coupled optimizer requires an off-diagonal controller and a diagonal control with matched probe cost. Do not make that claim from this pilot alone.

Log peak VRAM, token throughput, wall time, probe time, training FLOPs estimates, and validation NLL. Report exact hardware and CUDA versions. Do not present estimates as measured hardware FLOPs.

## Automated analysis

For each matched model depth, collect at least six independent probe files. Run:

```bash
python scripts/analyze.py --probes results/probes/*.json --out results/spectral_check.json
python scripts/estimate_cost.py results/adaptive/metrics.jsonl
```

The analysis script is a weak diagnostic. It is not the pre-registered H1 test. It does not identify the full Gram spectrum or show transfer across seeds or depths. Extend it for held-out model-level tests before any research claim.

## Agent handoff

Use `docs/AGENT.md` as the autonomous agent policy. Require a written plan before each experiment and a run manifest for each job. A job must stop at the assigned time limit. The agent must not turn exploratory checks into confirmatory evidence.

## Completed natural-text study

The fixed study uses WikiText-103 articles and an 8192-token vocabulary fitted on training articles only. See `configs/main_training.json` for the depth and seed grid. The training queue is `scripts/research/run_training_queue.py`. The final probe schedule is `configs/probe_schedule_v2.json`. All planned jobs are complete. See [the final report](results/summary.md) and [completion audit](results/completion_audit.json).

The revised probe uses saved AdamW state and three central finite-difference sizes. It saves raw Fisher matrices and readout covariance. The primary analysis is `scripts/research/analyze_h1.py`; the old `scripts/analyze.py` remains a limited legacy diagnostic. The primary analysis requires all planned probes, checks split identities, and rejects incomplete grids. Its settings and source hashes are in `configs/h1_analysis.json`, the numerical amendment `configs/h1_numerics_v2.json`, and `configs/analysis_freeze_v2.json`. The original protocol stopped on calibration finite-step nonlinearity; its files and costs are retained.

All primary probes passed their amended numerical checks. To reproduce the final analysis, use a fresh output path:

```bash
.venv/bin/python scripts/research/analyze_h1.py --manifest configs/probe_manifest_v2.json --numerics-plan configs/h1_numerics_v2.json --out /tmp/h1_analysis_recheck.json
.venv/bin/python scripts/research/report_cost.py
```

See `docs/COMPUTE.md` for the difference between measured job time and estimated arithmetic costs. MEASURED: H1 passed at the earlier checkpoint but failed at the final checkpoint. The overall gate failed. The final audit passed. H2 was not run. Total charged use was 20.8046 GPU-hours. This is a scoped negative transfer result, not a universal rejection of inverse-depth theory.

## Completed mechanism study

MEASURED: A separate study tested representation drift, optimizer direction drift, and residual functional interactions. All three full support rules failed. A fixed-predictor input attribution replicated on new checkpoints and unused articles: changed control features increased prediction error; changed readout features reduced it. The original H1 failure remains unchanged. No optimizer was developed. New use was 0.7265 GPU-hours. See [the mechanism report](results/mechanism/report.md), [methods](results/mechanism/methods.md), and [audit](results/mechanism/completion_audit.json).
# depth_coupled
