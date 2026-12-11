"""Load a training update into the standard RF3 inference engine."""

from pathlib import Path
from typing import TypedDict, cast

import torch
from omegaconf import DictConfig
from rf3.inference_engines.rf3 import RF3InferenceEngine


class StructureUpdate(TypedDict):
    base_checkpoint: str
    steps: int
    training_cases: list[str]
    structure: dict[str, torch.Tensor]


class StructureUpdateInferenceEngine(RF3InferenceEngine):
    def __init__(self, *, structure_update_path: str, **kwargs: object) -> None:
        self.structure_update_path = Path(structure_update_path)
        super().__init__(**kwargs)

    def initialize(self) -> DictConfig | None:
        if self.initialized_:
            return self.cfg
        result = super().initialize()
        checkpoint = cast(
            StructureUpdate,
            torch.load(
                self.structure_update_path, map_location="cpu", weights_only=True
            ),
        )
        if checkpoint["base_checkpoint"] != Path(self.ckpt_path).name:
            raise ValueError(
                "The structure update was trained from a different RF3 checkpoint"
            )
        wrapped = self.trainer.state["model"].module
        model: torch.nn.Module = (
            wrapped.shadow if hasattr(wrapped, "shadow") else wrapped
        )
        updates = checkpoint["structure"]
        expected = {
            name
            for name, _ in model.named_parameters()
            if not name.startswith("confidence_head.")
        }
        if set(updates) != expected:
            raise ValueError(
                "The checkpoint does not match the RF3 structure parameter set"
            )
        model.load_state_dict(updates, strict=False)
        print(
            f"Loaded structure update after {checkpoint['steps']} optimizer steps",
            flush=True,
        )
        return result
