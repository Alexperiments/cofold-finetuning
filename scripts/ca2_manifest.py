"""Types for the frozen CA2 benchmark manifest."""

import json
from pathlib import Path
from typing import Literal, TypedDict, cast

BenchmarkSplit = Literal["train", "validation", "test"]
EvaluationSplit = Literal["validation", "test"]


class Cofactor(TypedDict):
    ref_chain: str
    ccd_code: str
    chain_id: str


class CrystalCase(TypedDict):
    case_id: str
    pdb_id: str
    ligand_ccd: str
    ligand_chain: str
    protein_chain: str
    sequence: str
    smiles: str
    doi: str
    scaffold: str
    inchikey: str
    heavy_atoms: int
    resolution: float
    rscc: float
    reference_sha256: str
    cofactors: list[Cofactor]
    reference_zinc_ligand_min_distance_angstrom: float
    split_group: int


class BenchmarkCase(CrystalCase):
    split: BenchmarkSplit
    msa: str
    msa_rows: int


class ValidationRelative(CrystalCase):
    split: Literal["validation_relative"]


class Exclusion(TypedDict):
    pdb_id: str
    reason: str


class TrainingProtocol(TypedDict):
    scope: Literal["structure"]
    epochs: int
    learning_rate: float


class Manifest(TypedDict):
    target: str
    morgan_tanimoto_min_group_similarity: float
    homolog_source_sha256: str
    cases: list[BenchmarkCase | ValidationRelative]
    excluded: list[Exclusion]
    baseline_manifest_sha256: str
    test_groups: list[int]
    training_protocol: TrainingProtocol


def load_manifest(path: Path) -> Manifest:
    return cast(Manifest, json.loads(path.read_text()))


def benchmark_cases(
    manifest: Manifest, split: BenchmarkSplit | None = None
) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    for case in manifest["cases"]:
        if case["split"] == "validation_relative":
            continue
        if split is None or case["split"] == split:
            cases.append(case)
    return cases


def reference_path(case: CrystalCase, directory: Path) -> Path:
    return directory / f"{case['pdb_id']}.cif.gz"


def msa_path(case: BenchmarkCase, manifest_dir: Path) -> Path:
    return (manifest_dir / case["msa"]).resolve()
