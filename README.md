# Getting hands-on with protein–ligand co-folding

I fine-tuned RoseTTAFold3 (RF3) on 15 human carbonic anhydrase II (CA2) co-crystals and compared it with the pretrained checkpoint on separate experimental complexes. The project write-up covers the earlier model and target choices and includes interactive 3D structures. [Project write-up](https://alexperiments.github.io/projects/protein-ligand-co-folding/) · [CA2 experiment report](benchmarks/ca2-rf3-finetune-v1/report.md)

| Metric | Validation frozen | Validation tuned | Test frozen | Test tuned |
| --- | ---: | ---: | ---: | ---: |
| Usable top-ranked pose | 3/8 | 3/8 | 2/4 | 1/4 |
| Any usable pose across three samples | 5/8 | 6/8 | 4/4 | 2/4 |
| Median top-ranked ligand RMSD | 1.33 Å | 1.71 Å | 1.92 Å | 3.78 Å |

A usable pose has symmetry-corrected ligand RMSD of at most 2 Å after Cα alignment and passes PoseBusters. This test spans four complexes in two groups and one sampling seed. The paired results favor frozen RF3 for this pilot. [Frozen split and inputs](benchmarks/ca2-rf3-finetune-v1/manifest.json) · [Per-complex scores](benchmarks/ca2-rf3-finetune-v1/comparison.csv)

## Set up the GPU environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root with GNU Make. The lockfile was generated with uv 0.13.14. The GPU workflow uses Linux x86-64, Python 3.12, and an NVIDIA GPU with a CUDA-capable driver. The original run used an RTX A6000.

```sh
make setup-gpu
```

Setup creates `.venv-rf3` and fetches the pretrained checkpoint into `checkpoints/` and the CA2 files into `data/ca2/`. It verifies the checkpoint and crystal checksums. If an archive entry changes, reuse the exact frozen file from the original dataset backup. The two A3M alignments are included.

The pretrained checkpoint and its source are distributed under Foundry's BSD-3-Clause license. [Foundry license](https://github.com/RosettaCommons/foundry/blob/production/LICENSE.md)

## Fine-tune and predict

The manifest specifies two passes through the 15 training complexes at `1e-5`. The trainer updates the trunk, diffusion network, and distogram head while keeping the confidence head frozen. The saved structure update is loaded on top of the original checkpoint at inference.

```sh
make train
make predict
```

`make train` writes `checkpoints/structure.pt`. `make predict` uses that update for the tuned arm and writes the frozen and tuned results for both splits under `runs/`.

The original structure update is on the project RunPod network volume at `/workspace/cofold-finetuning/runs/ca2-rf3-finetune-v1/structure.pt`. If you have access to that volume, you can skip training and pass its path to `make predict UPDATE=/path/to/structure.pt`. Its SHA-256 is recorded alongside the base checkpoint hash. [Checkpoint checksums](benchmarks/ca2-rf3-finetune-v1/checkpoints.sha256)

## Score the predictions

Scoring runs on CPU. If you’re scoring on another machine, copy the four prediction directories into `runs/` there.

```sh
make setup-cpu
make score
```

`make setup-cpu` creates `.venv-eval` with Python 3.11 and fetches the CA2 data. `make score` writes crystal controls, top-ranked scores, and scores for all three samples into each prediction directory. Downloaded data, checkpoints, and raw run outputs stay outside version control. Run `make` to list the benchmark targets.

## Lint and format

Ruff is configured in `pyproject.toml`. Run the checks with uv.

```sh
uv run --locked --only-group lint ruff check
uv run --locked --only-group lint ruff format --check
```

Omit `--check` from the last command to apply formatting.
