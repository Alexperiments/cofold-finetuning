# RoseTTAFold3 fine-tuning on human carbonic anhydrase II

The training set contains 15 co-crystals from seven DOI entries clustered into four study and ligand-chemistry groups. Validation reuses the eight complexes from the pretrained pilot. The test panel was fixed before inference and contains four additional complexes across two groups. DOI, exact ligand identity, scaffold, and a Morgan fingerprint Tanimoto threshold of 0.70 define the groups. One test group shares depositors with training, so the test provides limited evidence about performance across labs. [Split manifest](manifest.json)

The January 2024 checkpoint was adapted for 30 AdamW updates at a learning rate of `1e-5`, with two passes through the training set. The run updated 353,558,339 structure-network parameters using the native diffusion and distogram losses, one recycle, and one diffusion noise draw per update. The forward pass used BF16 and the SVD alignment used FP32. The pretrained confidence head remained frozen.

Frozen and fine-tuned inference use the exact construct sequence, vertebrate MSA, ligand SMILES, and catalytic zinc without templates or crystal coordinates. Both use seed 101 with three samples, ten recycles, and 200 diffusion steps. Pose recovery requires symmetry-corrected ligand RMSD of 2 Å or less after CA2 Cα alignment and a PoseBusters pass. All four test crystal controls pass. One validation crystal control, 9T57, fails the aromatic-ring flatness check. [Scoring implementation](../../scripts/score_ca2.py)

## Results

| Metric | Validation frozen | Validation tuned | Test frozen | Test tuned |
|---|---:|---:|---:|---:|
| Top-ranked pose within 2 Å and PoseBusters pass | 3/8 | 3/8 | 2/4 | 1/4 |
| At least one of three poses meets both criteria | 5/8 | 6/8 | 4/4 | 2/4 |
| Top-ranked pose within 2 Å | 5/8 | 4/8 | 2/4 | 1/4 |
| Top-ranked pose passes PoseBusters | 4/8 | 5/8 | 3/4 | 3/4 |
| Median top-ranked ligand RMSD | 1.33 Å | 1.71 Å | 1.92 Å | 3.78 Å |
| Median top-ranked CA2 Cα RMSD | 0.18 Å | 0.19 Å | 0.23 Å | 0.24 Å |

30TA and 30XX, from the same study group, drove the test regression. The frozen model recovered a valid pose on each in at least one sample. All fine-tuned samples for both cases had ligand RMSD above 5 Å. Fine-tuning retained the top-ranked success on 9SNB and the lower-ranked success on 9SNC. Frozen RF3 reported a tie at the displayed score precision for 30TA. The pose scored as top-ranked matches the primary structure exported by RF3.

On validation, 31FJ gained a top-ranked success and 9T58 lost one. 9T58 still had a valid pose at 1.07 Å among its other two samples. 9H0W gained a valid lower-ranked pose at 1.59 Å. Median backbone RMSD changed by less than 0.02 Å on each panel. The paired results favor frozen RF3 for this pilot. The test covers four cases in two groups and the experiment evaluates one training schedule and sampling seed.

## Run artifacts

All 30 updates had finite loss and gradients. The optimizer loop took 352 seconds on an RTX A6000 and peak GPU usage measured by `nvidia-smi` was 11,974 MiB. The checkpoint stores the updated structure weights and loads on top of the original RF3 checkpoint. It is saved on the RunPod shared volume at `/workspace/cofold-finetuning/runs/ca2-rf3-finetune-v1/structure.pt`. The two fine-tuned inference stages successfully reloaded it. [Checkpoint checksums](checkpoints.sha256)

[Paired case scores](comparison.csv) · [Aggregate metrics](summary.json)
