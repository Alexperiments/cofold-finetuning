#!/usr/bin/env python3
"""Fine-tune the RF3 structure network on the frozen CA2 training split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
import torch
from atomworks.io import parse
from atomworks.io.config import ParseConfig
from atomworks.io.transforms.atom_array import add_iid_annotations
from ca2_manifest import BenchmarkCase, load_manifest
from lightning.fabric.utilities.apply_func import move_data_to_device
from omegaconf import DictConfig, OmegaConf
from rf3._core.metrics.losses import Loss
from rf3.data.pipelines import build_af3_transform_pipeline
from rf3.inference_engines.rf3 import RF3InferenceEngine
from rf3.model.RF3 import RF3, RF3WithConfidence
from rf3.trainers.rf3 import RF3Trainer

if TYPE_CHECKING:
    from biotite.structure import AtomArray
    from rf3_structure_update import StructureUpdate


class TrainingArgs(argparse.Namespace):
    manifest: Path
    structures: Path
    checkpoint: Path
    output: Path
    steps: int | None
    preflight: bool


class TrainingInput(TypedDict):
    atom_array: AtomArray
    chain_info: dict[str, dict[str, object]]
    example_id: str


def training_input(
    case: BenchmarkCase, manifest_dir: Path, structures: Path
) -> TrainingInput:
    crystal = structures / f"{case['pdb_id']}.cif.gz"
    if hashlib.sha256(crystal.read_bytes()).hexdigest() != case["reference_sha256"]:
        raise ValueError(f"{crystal} differs from the frozen reference")
    parsed = parse(
        crystal,
        config=ParseConfig.from_preset(
            "rcsb",
            model=1,
            build_assembly=None,
            hydrogen_policy="remove",
            add_missing_atoms=True,
        ),
    )
    assembly: AtomArray = parsed["asym_unit"][0]
    required = {case["protein_chain"], case["ligand_chain"]}
    required.update(component["ref_chain"] for component in case["cofactors"])
    array = assembly[np.isin(assembly.chain_id, list(required))]
    if set(array.chain_id) != required:
        raise ValueError(
            f"{case['pdb_id']} is missing selected chains {required - set(array.chain_id)}"
        )
    if "transformation_id" not in array.get_annotation_categories():
        array.set_annotation("transformation_id", np.full(len(array), "1"))
    array = add_iid_annotations(array, overwrite=False)
    chain_info: dict[str, dict[str, object]] = {
        chain: dict(parsed["chain_info"][chain]) for chain in required
    }
    chain_info[case["protein_chain"]]["msa_path"] = str(
        (manifest_dir / case["msa"]).resolve()
    )
    return {
        "atom_array": array,
        "chain_info": chain_info,
        "example_id": case["case_id"],
    }


def main(args: TrainingArgs) -> None:
    manifest = load_manifest(args.manifest)
    cases = [case for case in manifest["cases"] if case["split"] == "train"]
    if not cases:
        raise ValueError("No frozen training structures are available")
    missing = [
        case["pdb_id"]
        for case in cases
        if not (args.structures / f"{case['pdb_id']}.cif.gz").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing frozen training structures: {', '.join(missing)}"
        )
    pipeline = build_af3_transform_pipeline(
        is_inference=False,
        protein_msa_dirs=[],
        rna_msa_dirs=[],
        n_recycles=1,
        crop_size=None,
        crop_contiguous_probability=0,
        crop_spatial_probability=0,
        undesired_res_names=[],
        n_msa=128,
        diffusion_batch_size=1,
        n_conformers=8,
        input_contains_explicit_msa=True,
        raise_if_missing_msa_for_protein_of_length_n=10,
        add_residue_is_paired_feature=True,
        p_unconditional=1.0,
        p_give_polymer_ref_conf=0.0,
        p_give_non_polymer_ref_conf=0.0,
        residue_cache_dir=None,
        use_element_for_atom_names_of_atomized_tokens=True,
        fallback_conformer_to_input_coords=False,
    )
    if args.preflight:
        for case in cases:
            data = training_input(case, args.manifest.parent, args.structures)
            prepared = pipeline(data)
            if not prepared["ground_truth"]["mask_atom_lvl"].any():
                raise ValueError(f"{case['case_id']} has no resolved supervision atoms")
            print(
                json.dumps(
                    {
                        "preflight": case["case_id"],
                        "atoms": len(data["atom_array"]),
                        "chains": sorted(set(data["atom_array"].chain_id)),
                    }
                ),
                flush=True,
            )
        return

    engine = RF3InferenceEngine(ckpt_path=str(args.checkpoint.resolve()), seed=101)
    engine.initialize()
    trainer = engine.trainer
    resources = files("rf3").joinpath("configs/trainer/loss/losses")
    diffusion = cast(
        DictConfig,
        OmegaConf.create(resources.joinpath("diffusion_loss.yaml").read_text()),
    )
    diffusion.sigma_data = engine.cfg.model.net.diffusion_module.sigma_data
    distogram = OmegaConf.create(resources.joinpath("distogram_loss.yaml").read_text())
    wrapped = trainer.state["model"].module
    model: RF3WithConfidence = wrapped.shadow if hasattr(wrapped, "shadow") else wrapped
    model.train()
    model.requires_grad_(True)
    model.confidence_head.requires_grad_(False)
    loss = Loss(diffusion_loss=diffusion, distogram_loss=distogram).to("cuda")
    trainable: dict[str, torch.nn.Parameter] = {
        name: p for name, p in model.named_parameters() if p.requires_grad
    }
    protocol = manifest["training_protocol"]
    steps = args.steps if args.steps is not None else len(cases) * protocol["epochs"]
    optimizer = torch.optim.AdamW(
        trainable.values(), lr=protocol["learning_rate"], weight_decay=0
    )
    print(
        json.dumps(
            {
                "trainable_parameters": sum(p.numel() for p in trainable.values()),
                "scope": "structure",
                "training_cases": [case["case_id"] for case in cases],
            }
        ),
        flush=True,
    )
    # Keep one value per tensor on the GPU for the update sanity check.
    initial_parameters = {
        name: parameter.detach().flatten()[:1].clone()
        for name, parameter in trainable.items()
    }
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        started = time.monotonic()
        # Rebuild the noising and conformer features for this optimizer step.
        case = cases[(step - 1) % len(cases)]
        data = training_input(case, args.manifest.parent, args.structures)
        example = move_data_to_device(pipeline(data), torch.device("cuda"))
        optimizer.zero_grad(set_to_none=True)
        network_input = RF3Trainer._assemble_network_inputs(trainer, example)
        loss_input = RF3Trainer._assemble_loss_extra_info(trainer, example)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = RF3.forward(model, input=network_input, n_cycle=1)
        # Rigid alignment inside the diffusion loss uses a CUDA SVD.
        prediction["X_L"] = prediction["X_L"].float()
        prediction["distogram"] = prediction["distogram"].float()
        total, _ = loss(network_input, prediction, loss_input)
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        total.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable.values(), 1, error_if_nonfinite=True
        )
        optimizer.step()
        torch.cuda.synchronize()
        print(
            json.dumps(
                {
                    "step": step,
                    "case": case["case_id"],
                    "loss": total.item(),
                    "gradient_norm": gradient_norm.item(),
                    "seconds": time.monotonic() - started,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                }
            ),
            flush=True,
        )
    changed = [
        name
        for name, parameter in trainable.items()
        if not torch.equal(parameter.detach().flatten()[:1], initial_parameters[name])
    ]
    if not changed:
        raise RuntimeError("No monitored parameters updated")
    if not any(not name.startswith("diffusion_module.") for name in changed):
        raise RuntimeError("No monitored trunk parameters updated")
    print(json.dumps({"updated_tensors": len(changed)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".part")
    checkpoint: StructureUpdate = {
        "base_checkpoint": args.checkpoint.name,
        "steps": steps,
        "training_cases": [case["case_id"] for case in cases],
        "structure": {
            name: parameter.detach().cpu() for name, parameter in trainable.items()
        },
    }
    torch.save(checkpoint, temporary)
    temporary.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "structures", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--steps", type=int, help="Override the manifest's two-pass training schedule"
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate training inputs without updating weights",
    )
    args = parser.parse_args(namespace=TrainingArgs())
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    main(args)
