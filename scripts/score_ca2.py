#!/usr/bin/env python3
"""Score CA2 crystal controls and RF3 validation or test predictions."""

import argparse
import csv
import json
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import TypedDict, cast

import gemmi
import numpy as np
from ca2_manifest import (
    BenchmarkCase,
    BenchmarkSplit,
    EvaluationSplit,
    benchmark_cases,
    load_manifest,
    reference_path,
)
from numpy.typing import NDArray
from posebusters import PoseBusters
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from script_io import verify_sha256

Coordinate = tuple[float, float, float]
FloatArray = NDArray[np.float64]
CrystalControlTask = tuple[BenchmarkCase, Path, Path]
SampleTask = tuple[BenchmarkCase, Path, Path, Path, Path, int, bool]

BOND_ORDERS: dict[str, Chem.BondType] = {
    "SING": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
    "AROM": Chem.BondType.AROMATIC,
}


class ScoreArgs(argparse.Namespace):
    manifest: Path
    references: Path
    ccd: Path
    output: Path
    predictions: Path | None
    split: EvaluationSplit


class ConfidenceSummary(TypedDict):
    ranking_score: float


class PoseScore(TypedDict):
    pdb_id: str
    ligand_ccd: str
    split: BenchmarkSplit
    split_group: int
    ligand_rmsd_angstrom: float
    ca2_ca_rmsd_angstrom: float
    matched_ca: int
    within_2a: bool
    posebusters_valid: bool
    within_2a_and_valid: bool
    posebusters_failed: str
    posebusters_unavailable: str
    ranking_score: float


class SampleScore(PoseScore):
    sample: int
    is_top_ranked: bool
    zinc_ligand_min_distance_angstrom: float
    reference_zinc_ligand_min_distance_angstrom: float


class CrystalControl(TypedDict):
    pdb_id: str
    valid: bool
    failed: str
    unavailable: str


def read_reference(path: Path, case: BenchmarkCase) -> gemmi.cif.Block:
    verify_sha256(path, case["reference_sha256"])
    return gemmi.cif.read(str(path)).sole_block()


def atom_rows(block: gemmi.cif.Block) -> gemmi.cif.Table:
    return block.find(
        "_atom_site.",
        [
            "label_asym_id",
            "label_seq_id",
            "label_comp_id",
            "label_atom_id",
            "type_symbol",
            "occupancy",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ],
    )


def protein_ca(
    block: gemmi.cif.Block, chain: str
) -> dict[str, tuple[float, str, Coordinate]]:
    by_position: dict[str, tuple[float, str, Coordinate]] = {}
    for asym, position, residue, name, element, occupancy, x, y, z in atom_rows(block):
        if asym != chain or name != "CA" or element != "C" or position in {".", "?"}:
            continue
        occupancy_value = float(occupancy)
        if occupancy_value > 0 and occupancy_value > by_position.get(position, (0,))[0]:
            by_position[position] = (
                occupancy_value,
                residue,
                (float(x), float(y), float(z)),
            )
    return by_position


def ligand_coords(
    block: gemmi.cif.Block, chain: str, residue: str
) -> dict[str, Coordinate]:
    coords: dict[str, Coordinate] = {}
    for asym, _, component, name, element, occupancy, x, y, z in atom_rows(block):
        if asym == chain and component == residue and element.upper() not in {"H", "D"}:
            if name in coords or float(occupancy) <= 0:
                raise ValueError(f"Ambiguous heavy atom {chain}/{residue}/{name}")
            coords[name] = (float(x), float(y), float(z))
    return coords


def reference_graph(ccd_file: Path) -> tuple[Chem.Mol, list[str]]:
    document = gemmi.cif.read(str(ccd_file))
    block = document.sole_block()
    editable = Chem.RWMol()
    index: dict[str, int] = {}
    for name, element, charge in block.find(
        "_chem_comp_atom.", ["atom_id", "type_symbol", "charge"]
    ):
        if element.upper() in {"H", "D"}:
            continue
        atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(int(charge))
        index[name] = editable.AddAtom(atom)
    for first, second, order in block.find(
        "_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"]
    ):
        if first in index and second in index:
            editable.AddBond(index[first], index[second], BOND_ORDERS[order])
    molecule = editable.GetMol()
    Chem.SanitizeMol(molecule)
    return molecule, list(index)


def posed_molecule(
    molecule: Chem.Mol, coordinates: Sequence[Coordinate] | FloatArray
) -> Chem.Mol:
    posed = Chem.Mol(molecule)
    posed.RemoveAllConformers()
    conformer = Chem.Conformer(posed.GetNumAtoms())
    conformer.Set3D(True)
    for index, (x, y, z) in enumerate(coordinates):
        conformer.SetAtomPosition(index, (x, y, z))
    posed.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(posed, replaceExistingTags=True)
    return posed


def crystal_ligand(
    case: BenchmarkCase, reference: gemmi.cif.Block, ccd: Path
) -> Chem.Mol:
    ligand = case["ligand_ccd"]
    graph, atom_ids = reference_graph(ccd / f"{ligand}.cif")
    coordinates = ligand_coords(reference, case["ligand_chain"], ligand)
    if set(coordinates) != set(atom_ids):
        raise ValueError(
            f"{case['pdb_id']} reference ligand heavy atoms differ from the CCD"
        )
    return posed_molecule(graph, [coordinates[name] for name in atom_ids])


def predicted_ligand(
    case: BenchmarkCase, prediction: gemmi.cif.Block
) -> tuple[Chem.Mol, FloatArray]:
    (component,) = {
        comp for chain, _, comp, *_ in atom_rows(prediction) if chain == "B"
    }
    coordinates = ligand_coords(prediction, "B", component)
    molecule = Chem.MolFromSmiles(case["smiles"])

    # RF3 names atoms by element and zero-based occurrence in SMILES order.
    counters: Counter[str] = Counter()
    names: list[str] = []
    for atom in molecule.GetAtoms():
        element = atom.GetSymbol().upper()
        names.append(f"{element}{counters[element]}")
        counters[element] += 1
    if set(names) != set(coordinates):
        raise ValueError(
            f"{case['pdb_id']} RF3 ligand atom names differ from the SMILES atom order"
        )
    return molecule, np.array([coordinates[name] for name in names])


def protein_alignment(
    predicted: FloatArray, reference: FloatArray
) -> tuple[FloatArray, FloatArray, float]:
    predicted_center = predicted.mean(axis=0)
    reference_center = reference.mean(axis=0)
    left, _, right = np.linalg.svd(
        (predicted - predicted_center).T @ (reference - reference_center)
    )
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rotation = left @ right
    shift = reference_center - predicted_center @ rotation
    rmsd = float(
        np.sqrt(
            np.mean(np.sum((predicted @ rotation + shift - reference) ** 2, axis=1))
        )
    )
    return rotation, shift, rmsd


def posebusters_checks(
    original_ligand: Chem.Mol, reference_ligand: Chem.Mol, protein_pdb: Path
) -> tuple[list[str], list[str]]:
    buster = PoseBusters(config="redock", max_workers=0)
    arguments = dict(
        mol_pred=original_ligand, mol_true=reference_ligand, mol_cond=protein_pdb
    )
    try:
        checks: dict[str, object] = buster.bust(**arguments).iloc[0].to_dict()
    except IndexError as error:
        # PoseBusters 0.6.0 mislogs the missing UFF parameter assertion instead of returning NA.
        if str(error.__context__) != "UFF parameters missing for molecule.":
            raise
        config = deepcopy(buster.config)
        config["modules"] = [
            module
            for module in config["modules"]
            if module["function"] != "energy_ratio"
        ]
        checks = (
            PoseBusters(config=config, max_workers=0)
            .bust(**arguments)
            .iloc[0]
            .to_dict()
        )
        checks["internal_energy"] = None
    # RMSD is scored above in the CA2-aligned frame.
    validity_checks = {
        name: value
        for name, value in checks.items()
        if not name.lower().startswith("rmsd")
    }
    if not validity_checks or "mol_cond_loaded" not in validity_checks:
        raise ValueError(
            f"PoseBusters did not return all physical checks for {protein_pdb}"
        )
    failed = sorted(
        name
        for name, value in validity_checks.items()
        if not isinstance(value, (bool, np.bool_)) or not value
    )
    unavailable = sorted(
        name
        for name, value in validity_checks.items()
        if not isinstance(value, (bool, np.bool_))
    )
    return failed, unavailable


def score_case(
    case: BenchmarkCase,
    references: Path,
    ccd: Path,
    work: Path,
    prediction_path: Path,
    prediction: gemmi.cif.Block,
) -> PoseScore:
    pdb_id, ligand = case["pdb_id"], case["ligand_ccd"]
    reference = read_reference(reference_path(case, references), case)
    model_id = prediction_path.stem.removesuffix("_model")
    confidence_file = prediction_path.with_name(f"{model_id}_summary_confidences.json")
    ref_ca = protein_ca(reference, case["protein_chain"])
    pred_ca = protein_ca(prediction, "A")
    shared = [i for i in ref_ca if i in pred_ca and ref_ca[i][1] == pred_ca[i][1]]
    if len(shared) < 120 or len(shared) < 0.9 * len(ref_ca):
        raise ValueError(f"{pdb_id} has too few matched Cα atoms ({len(shared)})")
    rotation, shift, ca_rmsd = protein_alignment(
        np.array([pred_ca[i][2] for i in shared]),
        np.array([ref_ca[i][2] for i in shared]),
    )
    ref_ligand = crystal_ligand(case, reference, ccd)
    input_mol, pred_xyz = predicted_ligand(case, prediction)
    original_ligand = posed_molecule(input_mol, pred_xyz)
    aligned_ligand = posed_molecule(input_mol, pred_xyz @ rotation + shift)
    rmsd = rdMolAlign.CalcRMS(aligned_ligand, ref_ligand)
    conditioned = gemmi.make_structure_from_block(prediction)
    conditioned.merge_chain_parts()
    conditioned[0].remove_chain("B")
    condition_path = work / f"{model_id}.pdb"
    conditioned.write_minimal_pdb(str(condition_path))
    failed, unavailable = posebusters_checks(
        original_ligand, ref_ligand, condition_path
    )
    return {
        "pdb_id": pdb_id,
        "ligand_ccd": ligand,
        "split": case["split"],
        "split_group": case["split_group"],
        "ligand_rmsd_angstrom": round(rmsd, 6),
        "ca2_ca_rmsd_angstrom": round(ca_rmsd, 6),
        "matched_ca": len(shared),
        "within_2a": rmsd <= 2,
        "posebusters_valid": not failed,
        "within_2a_and_valid": rmsd <= 2 and not failed,
        "posebusters_failed": "|".join(failed),
        "posebusters_unavailable": "|".join(unavailable),
        "ranking_score": cast(
            ConfidenceSummary, json.loads(confidence_file.read_text())
        )["ranking_score"],
    }


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def crystal_control(task: CrystalControlTask) -> CrystalControl:
    case, references, ccd = task
    pdb_id = case["pdb_id"]
    reference = read_reference(reference_path(case, references), case)
    molecule = crystal_ligand(case, reference, ccd)
    structure = gemmi.make_structure_from_block(reference)
    structure.merge_chain_parts()
    keep = {case["protein_chain"], case["cofactors"][0]["ref_chain"]}
    for chain in structure[0]:
        for index in reversed(range(len(chain))):
            if chain[index].subchain not in keep:
                del chain[index]
    retained = {res.subchain for chain in structure[0] for res in chain}
    if retained != keep:
        raise ValueError(f"{pdb_id} crystal context lacks the protein or zinc chain")
    for chain in structure[0]:
        chain.name = (
            "A" if any(res.subchain == case["protein_chain"] for res in chain) else "C"
        )
    with tempfile.TemporaryDirectory() as tmp:
        condition = Path(tmp) / "crystal-context.pdb"
        structure.write_minimal_pdb(str(condition))
        failed, unavailable = posebusters_checks(molecule, molecule, condition)
    return {
        "pdb_id": pdb_id,
        "valid": not failed,
        "failed": "|".join(failed),
        "unavailable": "|".join(unavailable),
    }


def score_sample(task: SampleTask) -> SampleScore:
    case, references, ccd, work, structure, sample, is_top_ranked = task
    block = gemmi.cif.read(str(structure)).sole_block()
    result = score_case(case, references, ccd, work, structure, block)
    zinc: list[Coordinate] = []
    ligand: list[Coordinate] = []
    for chain, _, _, _, element, _, x, y, z in atom_rows(block):
        if chain == "C" and element.upper() == "ZN":
            zinc.append((float(x), float(y), float(z)))
        if chain == "B" and element.upper() not in ("H", "D"):
            ligand.append((float(x), float(y), float(z)))
    if len(zinc) != 1:
        raise ValueError(f"{structure} did not predict one catalytic zinc ion")
    distance = np.linalg.norm(np.array(ligand) - zinc[0], axis=1).min()
    return {
        "sample": sample,
        "is_top_ranked": is_top_ranked,
        **result,
        "zinc_ligand_min_distance_angstrom": round(float(distance), 4),
        "reference_zinc_ligand_min_distance_angstrom": case[
            "reference_zinc_ligand_min_distance_angstrom"
        ],
    }


def sample_tasks(
    case: BenchmarkCase, predictions: Path, references: Path, ccd: Path, work: Path
) -> list[SampleTask]:
    pdb_id = case["pdb_id"]
    folder = predictions / pdb_id
    with (folder / f"{pdb_id}_ranking_scores.csv").open(newline="") as file:
        ranking_rows = list(csv.DictReader(file))
    if len(ranking_rows) != 3:
        raise ValueError(f"{pdb_id} has {len(ranking_rows)} samples, expected three")
    top_sample = int(
        max(ranking_rows, key=lambda row: float(row["ranking_score"]))["sample"]
    )
    tasks = []
    for row in ranking_rows:
        seed, sample = int(row["seed"]), int(row["sample"])
        name = f"seed-{seed}_sample-{sample}"
        structure = folder / name / f"{pdb_id}_{name}_model.cif"
        tasks.append(
            (case, references, ccd, work, structure, sample, sample == top_sample)
        )
    return tasks


def main(args: ScoreArgs) -> None:
    cases = benchmark_cases(load_manifest(args.manifest), args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        controls = list(
            pool.map(
                crystal_control, [(case, args.references, args.ccd) for case in cases]
            )
        )
        write_csv(args.output / "crystal-controls.csv", controls)
        if args.predictions is None:
            return

        work = args.output / "posebusters-inputs"
        work.mkdir(exist_ok=True)
        tasks = [
            task
            for case in cases
            for task in sample_tasks(
                case, args.predictions, args.references, args.ccd, work
            )
        ]
        scores = list(pool.map(score_sample, tasks))
        write_csv(args.output / "scores-all-samples.csv", scores)
        write_csv(
            args.output / "scores.csv", [row for row in scores if row["is_top_ranked"]]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "references", "ccd", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    main(parser.parse_args(namespace=ScoreArgs()))
