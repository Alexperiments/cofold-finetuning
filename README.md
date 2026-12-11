# Getting hands-on with protein–ligand co-folding

I fine-tuned RoseTTAFold3 (RF3) on 15 human carbonic anhydrase II (CA2) co-crystals and compared it with the pretrained checkpoint on separate experimental complexes. The project write-up covers the earlier model and target choices and includes interactive 3D structures. [Project write-up](https://alexperiments.github.io/projects/protein-ligand-co-folding/) · [CA2 experiment report](benchmarks/ca2-rf3-finetune-v1/report.md)

| Metric | Validation frozen | Validation tuned | Test frozen | Test tuned |
| --- | ---: | ---: | ---: | ---: |
| Usable top-ranked pose | 3/8 | 3/8 | 2/4 | 1/4 |
| Any usable pose across three samples | 5/8 | 6/8 | 4/4 | 2/4 |
| Median top-ranked ligand RMSD | 1.33 Å | 1.71 Å | 1.92 Å | 3.78 Å |

A usable pose has symmetry-corrected ligand RMSD of at most 2 Å after Cα alignment and passes PoseBusters. This test spans four complexes in two groups and one sampling seed. The paired results favor frozen RF3 for this pilot. [Frozen split and inputs](benchmarks/ca2-rf3-finetune-v1/manifest.json) · [Per-complex scores](benchmarks/ca2-rf3-finetune-v1/comparison.csv)

## Set up the GPU environment

The training run used Linux x86-64, Python 3.12, an RTX A6000, and a CUDA-capable NVIDIA driver. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the commands from the repository root. The lockfile was generated with uv 0.13.14. It provides a Linux x86-64 RF3 group for Python 3.12 and a separate CPU scoring group. The two A3M alignments are included.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-rf3
uv sync --locked --python 3.12 --only-group rf3

benchmark=benchmarks/ca2-rf3-finetune-v1
dataset=data/ca2
mkdir -p checkpoints
base=checkpoints/rf3_foundry_01_24_latest_remapped.ckpt
curl --fail --location --output "$base" \
  https://files.ipd.uw.edu/pub/rf3/rf3_foundry_01_24_latest_remapped.ckpt
awk 'NR == 1' "$benchmark/checkpoints.sha256" | (cd checkpoints && sha256sum --check)
uv run --locked --only-group rf3 python scripts/fetch_ca2.py "$benchmark/manifest.json" "$dataset"
```

The downloader checks each crystal against the manifest SHA-256. If an archive entry changes, reuse the exact frozen file from the original dataset backup. The pretrained checkpoint and its source are distributed under Foundry's BSD-3-Clause license. [Foundry license](https://github.com/RosettaCommons/foundry/blob/production/LICENSE.md)

## Fine-tune and predict

The manifest specifies two passes through the 15 training complexes at `1e-5`. The trainer updates the trunk, diffusion network, and distogram head while keeping the confidence head frozen. The saved structure update is loaded on top of the original checkpoint at inference.

```bash
export OMP_NUM_THREADS=2
update=checkpoints/structure.pt
uv run --locked --only-group rf3 python scripts/train_rf3.py "$benchmark/manifest.json" "$dataset/references" "$base" "$update"

for split in validation test; do
  uv run --locked --only-group rf3 python scripts/predict_rf3.py "$benchmark/manifest.json" rf3 "$base" \
    "runs/frozen-$split" --split "$split"
  uv run --locked --only-group rf3 python scripts/predict_rf3.py "$benchmark/manifest.json" rf3 "$base" \
    "runs/tuned-$split" --split "$split" --structure-update "$update"
done
```

The original structure update is on the project RunPod network volume at `/workspace/cofold-finetuning/runs/ca2-rf3-finetune-v1/structure.pt`. If you have access to that volume, you can reuse it instead of training again. Its SHA-256 is recorded alongside the base checkpoint hash. [Checkpoint checksums](benchmarks/ca2-rf3-finetune-v1/checkpoints.sha256)

## Score the predictions

Scoring runs on CPU. The four prediction directories can be copied to a local machine before this step.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-eval
uv sync --locked --python 3.11

benchmark=benchmarks/ca2-rf3-finetune-v1
dataset=data/ca2
for split in validation test; do
  for arm in frozen tuned; do
    run="runs/$arm-$split"
    uv run --locked python scripts/score_ca2.py "$benchmark/manifest.json" "$dataset/references" "$dataset/ccd" \
      "$run" --split "$split" --predictions "$run"
  done
done
```

The scorer writes crystal controls, top-ranked scores, and scores for all three samples. Downloaded data, checkpoints, and raw run outputs stay outside version control.

## Lint and format

```bash
uv run --locked --only-group lint ruff check
uv run --locked --only-group lint ruff format --check
```

Run `ruff format` without `--check` to apply formatting.
