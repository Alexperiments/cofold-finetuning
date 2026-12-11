#!/usr/bin/env python3
"""Predict a CA2 split with the frozen or fine-tuned RF3 checkpoint."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import TypedDict

from ca2_manifest import BenchmarkSplit, load_manifest


class PredictionArgs(argparse.Namespace):
    manifest: Path
    rf3: Path
    checkpoint: Path
    output: Path
    split: BenchmarkSplit
    limit: int | None
    structure_update: Path | None


class ProteinInput(TypedDict):
    seq: str
    chain_id: str
    msa_path: str


class LigandInput(TypedDict):
    smiles: str
    chain_id: str


class CofactorInput(TypedDict):
    ccd_code: str
    chain_id: str


class PredictionInput(TypedDict):
    name: str
    components: list[ProteinInput | LigandInput | CofactorInput]


def main(args: PredictionArgs) -> None:
    manifest = load_manifest(args.manifest)
    cases = [
        case
        for case in manifest["cases"]
        if case["split"] != "validation_relative" and case["split"] == args.split
    ]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError(f"No cases in split {args.split}")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs: list[PredictionInput] = []
    for case in cases:
        components: list[ProteinInput | LigandInput | CofactorInput] = [
            {
                "seq": case["sequence"],
                "chain_id": "A",
                "msa_path": str((args.manifest.parent / case["msa"]).resolve()),
            },
            {"smiles": case["smiles"], "chain_id": "B"},
        ]
        for cofactor in case["cofactors"]:
            components.append(
                {"ccd_code": cofactor["ccd_code"], "chain_id": cofactor["chain_id"]}
            )
        inputs.append({"name": case["case_id"], "components": components})
    input_path = args.output.resolve() / "inputs.json"
    input_path.write_text(json.dumps(inputs, indent=2) + "\n")
    command = [
        str(args.rf3),
        "fold",
        f"inputs={input_path}",
        f"out_dir={args.output.resolve()}",
        f"ckpt_path={args.checkpoint.resolve()}",
        "seed=101",
        "n_recycles=10",
        "num_steps=200",
        "diffusion_batch_size=3",
        "early_stopping_plddt_threshold=0",
        "raise_if_missing_msa_for_protein_of_length_n=10",
        "one_model_per_file=true",
        "fallback_conformer_to_input_coords=false",
    ]
    env = os.environ.copy()
    if args.structure_update:
        command.extend(
            [
                "_target_=rf3_structure_update.StructureUpdateInferenceEngine",
                f"+structure_update_path={args.structure_update.resolve()}",
            ]
        )
        script_dir = str(Path(__file__).resolve().parent)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (script_dir, env.get("PYTHONPATH", "")))
        )
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "rf3", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--structure-update", type=Path)
    main(parser.parse_args(namespace=PredictionArgs()))
