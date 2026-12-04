from __future__ import annotations

import importlib
import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import torch

from model_config import LMConfig, model_dtype_for_precision
from modeling import AutoregressiveLM

if TYPE_CHECKING:
    from checkpointing import TrainingCheckpoint
    from experiments.a4_stability.p2_rnn_depth import PlainRNN

    LanguageModel = AutoregressiveLM | PlainRNN

PathLike = str | os.PathLike[str]
Device = str | torch.device | int

MODEL_FORMAT_VERSION = 1
TRAINING_CHECKPOINT_VERSION = 1
CONFIG_FILENAME = "config.json"
WEIGHTS_FILENAME = "model.pt"
METADATA_FILENAME = "metadata.json"


class ModelBuilder(Protocol):
    def __call__(
        self,
        config: LMConfig,
        /,
        *,
        dtype: torch.dtype,
        qk_norm: bool,
        tie_word_embeddings: bool,
        dropout: float,
        **kwargs: object,
    ) -> LanguageModel: ...


class _SavableModel(Protocol):
    @property
    def config(self) -> LMConfig | Mapping[str, object]: ...

    def state_dict(self) -> Mapping[str, object]: ...


class _ModelWeights(TypedDict):
    format_version: int
    model_state: Mapping[str, object]


def _atomic_json_write(payload: Mapping[str, object], final_path: PathLike) -> None:
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(
        f"{final_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, final_path)


def _atomic_torch_save(payload: _ModelWeights, final_path: PathLike) -> None:
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(
        f"{final_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    torch.save(payload, tmp_path)
    os.replace(tmp_path, final_path)


def model_config_path(model_path: PathLike) -> Path:
    return Path(model_path) / CONFIG_FILENAME


def model_weights_path(model_path: PathLike) -> Path:
    return Path(model_path) / WEIGHTS_FILENAME


def model_metadata_path(model_path: PathLike) -> Path:
    return Path(model_path) / METADATA_FILENAME


def is_native_model_dir(model_path: PathLike) -> bool:
    model_path = Path(model_path)
    return (
        model_config_path(model_path).is_file()
        and model_weights_path(model_path).is_file()
    )


def load_model_metadata(model_path: PathLike) -> dict[str, object]:
    metadata_path = model_metadata_path(model_path)
    if not metadata_path.is_file():
        return {}
    with open(metadata_path) as f:
        return cast("dict[str, object]", json.load(f))


def qk_norm_from_metadata(metadata: object, *, default: bool = True) -> bool:
    if not isinstance(metadata, dict):
        return default
    return bool(metadata.get("qk_norm", default))


def tie_word_embeddings_from_metadata(
    metadata: object, *, default: bool = False
) -> bool:
    if not isinstance(metadata, dict):
        return default
    return bool(metadata.get("tie_word_embeddings", default))


def dropout_from_metadata(metadata: object, *, default: float = 0.0) -> float:
    if not isinstance(metadata, dict):
        return default
    return float(metadata.get("dropout", default))


def resolve_model_builder(builder_path: str | None) -> ModelBuilder | None:
    if builder_path is None:
        return None
    if not isinstance(builder_path, str):
        raise TypeError(
            f"model_builder must be an import path string, got {builder_path!r}."
        )
    module_name, _, qualname = builder_path.partition(":")
    if not module_name or not qualname:
        raise ValueError(
            "model_builder must look like 'module:function_or_class', "
            f"got {builder_path!r}."
        )
    resolved: object = importlib.import_module(module_name)
    for part in qualname.split("."):
        resolved = getattr(resolved, part)
    if not callable(resolved):
        raise TypeError(
            f"model_builder {builder_path!r} did not resolve to a callable."
        )
    return cast(ModelBuilder, resolved)


def resolve_qk_norm(
    metadata: object, requested_qk_norm: bool | None, model_path: PathLike
) -> bool:
    saved_qk_norm = qk_norm_from_metadata(metadata)
    if requested_qk_norm is None:
        return saved_qk_norm
    requested_qk_norm = bool(requested_qk_norm)
    if (
        isinstance(metadata, dict)
        and "qk_norm" in metadata
        and requested_qk_norm != saved_qk_norm
    ):
        raise ValueError(
            f"qk_norm={requested_qk_norm} does not match saved model at "
            f"{model_path}: qk_norm={saved_qk_norm}."
        )
    return requested_qk_norm


def resolve_tie_word_embeddings(
    metadata: object,
    requested_tie_word_embeddings: bool | None,
    model_path: PathLike,
) -> bool:
    saved_tie_word_embeddings = tie_word_embeddings_from_metadata(metadata)
    if requested_tie_word_embeddings is None:
        return saved_tie_word_embeddings
    requested_tie_word_embeddings = bool(requested_tie_word_embeddings)
    if (
        isinstance(metadata, dict)
        and "tie_word_embeddings" in metadata
        and requested_tie_word_embeddings != saved_tie_word_embeddings
    ):
        raise ValueError(
            f"tie_word_embeddings={requested_tie_word_embeddings} does not match "
            f"saved model at {model_path}: "
            f"tie_word_embeddings={saved_tie_word_embeddings}."
        )
    return requested_tie_word_embeddings


def resolve_dropout(
    metadata: object, requested_dropout: float | None, model_path: PathLike
) -> float:
    saved_dropout = dropout_from_metadata(metadata)
    if requested_dropout is None:
        return saved_dropout
    requested_dropout = float(requested_dropout)
    if (
        isinstance(metadata, dict)
        and "dropout" in metadata
        and requested_dropout != saved_dropout
    ):
        raise ValueError(
            f"dropout={requested_dropout} does not match saved model at "
            f"{model_path}: dropout={saved_dropout}."
        )
    return requested_dropout


def save_model(
    model: _SavableModel,
    model_path: PathLike,
    metadata: Mapping[str, object] | None = None,
    model_state: Mapping[str, object] | None = None,
) -> None:
    model_path = Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    config = model.config
    if not isinstance(config, LMConfig):
        config = LMConfig.from_dict(config)
    saved_metadata = dict(metadata or {})
    saved_metadata.setdefault("qk_norm", bool(getattr(model, "qk_norm", True)))
    saved_metadata.setdefault(
        "tie_word_embeddings",
        bool(getattr(model, "tie_word_embeddings", False)),
    )
    saved_metadata.setdefault("dropout", float(getattr(model, "dropout", 0.0)))
    payload: _ModelWeights = {
        "format_version": MODEL_FORMAT_VERSION,
        "model_state": model.state_dict() if model_state is None else model_state,
    }
    _atomic_json_write(config.to_dict(), model_config_path(model_path))
    _atomic_torch_save(payload, model_weights_path(model_path))
    _atomic_json_write(saved_metadata, model_metadata_path(model_path))


def load_model_config(model_path: PathLike) -> LMConfig:
    model_path = Path(model_path)
    if model_path.is_file():
        payload = load_training_checkpoint(model_path)
        return model_config_from_training_checkpoint(payload, model_path)
    with open(model_config_path(model_path)) as f:
        return LMConfig.from_dict(json.load(f))


def load_training_checkpoint(checkpoint_path: PathLike) -> TrainingCheckpoint:
    checkpoint_path = Path(checkpoint_path)
    payload = cast(
        "TrainingCheckpoint",
        torch.load(checkpoint_path, map_location="cpu", weights_only=False),
    )
    version = payload.get("version")
    if version != TRAINING_CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported training checkpoint version at {checkpoint_path}: {version}"
        )
    return payload


def model_config_from_training_checkpoint(
    payload: TrainingCheckpoint, checkpoint_path: PathLike
) -> LMConfig:
    metadata = payload.get("metadata") or {}
    model_config = metadata.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(
            f"Training checkpoint at {checkpoint_path} does not contain model_config "
            "metadata."
        )
    return LMConfig.from_dict(model_config)


def load_model(
    model_path: PathLike,
    device: Device = "cpu",
    precision: str = "mp",
    qk_norm: bool | None = None,
    tie_word_embeddings: bool | None = None,
    dropout: float | None = None,
) -> LanguageModel:
    model_path = Path(model_path)
    if model_path.is_file():
        payload = load_training_checkpoint(model_path)
        config = model_config_from_training_checkpoint(payload, model_path)
        state_dict = payload["model_state"]
        metadata = payload.get("metadata") or {}
    elif is_native_model_dir(model_path):
        config = load_model_config(model_path)
        weights = cast(
            "_ModelWeights",
            torch.load(
                model_weights_path(model_path),
                map_location="cpu",
                weights_only=False,
            ),
        )
        version = weights.get("format_version")
        if version != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported model format version: {version}")
        state_dict = weights["model_state"]
        metadata = load_model_metadata(model_path)
    else:
        raise FileNotFoundError(f"No native dl_alchemy model found at {model_path}.")

    qk_norm = resolve_qk_norm(metadata, qk_norm, model_path)
    tie_word_embeddings = resolve_tie_word_embeddings(
        metadata,
        tie_word_embeddings,
        model_path,
    )
    dropout = resolve_dropout(metadata, dropout, model_path)
    dtype = model_dtype_for_precision(precision)
    model_builder = cast("str | None", metadata.get("model_builder"))
    model_builder_kwargs = cast(
        "Mapping[str, object]", metadata.get("model_builder_kwargs") or {}
    )
    builder = resolve_model_builder(model_builder)
    if builder is None:
        model = AutoregressiveLM(
            config,
            dtype=dtype,
            qk_norm=qk_norm,
            tie_word_embeddings=tie_word_embeddings,
            dropout=dropout,
        )
    else:
        model = builder(
            config,
            dtype=dtype,
            qk_norm=qk_norm,
            tie_word_embeddings=tie_word_embeddings,
            dropout=dropout,
            **model_builder_kwargs,
        )
    model.load_state_dict(state_dict, strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model
