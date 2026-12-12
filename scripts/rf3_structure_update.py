"""Load a training update into the standard RF3 inference engine."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import torch
from omegaconf import DictConfig
from rf3.inference_engines.rf3 import RF3InferenceEngine

if TYPE_CHECKING:
    from rf3.model.RF3 import RF3WithConfidence


class StructureUpdate(TypedDict):
    base_checkpoint: str
    steps: int
    training_cases: list[str]
    structure: dict[str, torch.Tensor]


def unwrap_model(engine: RF3InferenceEngine) -> RF3WithConfidence:
    wrapped = engine.trainer.state["model"].module
    return getattr(wrapped, "shadow", wrapped)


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
        model = unwrap_model(self)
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
