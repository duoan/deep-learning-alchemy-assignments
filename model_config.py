from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TypedDict, cast

import torch

VALID_PRECISIONS = {"fp32", "bf16", "mp"}
DEFAULT_VOCAB_SIZE = 4096
DEFAULT_CONTEXT_LENGTH = 1024
DEFAULT_MAX_POSITION_EMBEDDINGS = 131_072
DEPTHS = range(4, 19)


class _RequiredLMConfigFields(TypedDict):
    name: str
    vocab_size: int
    context_length: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int


class _LMConfigFields(_RequiredLMConfigFields, total=False):
    head_dim: int
    max_position_embeddings: int


@dataclass(frozen=True)
class LMConfig:
    name: str
    vocab_size: int
    context_length: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int = 64
    max_position_embeddings: int = DEFAULT_MAX_POSITION_EMBEDDINGS

    def __post_init__(self) -> None:
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError(
                "hidden_size must equal num_attention_heads * head_dim: "
                f"{self.hidden_size} != {self.num_attention_heads} * {self.head_dim}"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads: "
                f"{self.num_attention_heads} % {self.num_key_value_heads}"
            )
        if self.context_length > self.max_position_embeddings:
            raise ValueError(
                "context_length cannot exceed max_position_embeddings: "
                f"{self.context_length} > {self.max_position_embeddings}"
            )

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LMConfig:
        fields = cls.__dataclass_fields__
        values = cast(
            _LMConfigFields, {key: data[key] for key in fields if key in data}
        )
        return cls(**values)


def model_dtype_for_precision(precision: str) -> torch.dtype:
    validate_precision(precision)
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def validate_precision(precision: str) -> None:
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Invalid precision={precision!r}. Expected one of {sorted(VALID_PRECISIONS)}."
        )


def depth_model_config(
    depth: int,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
) -> LMConfig:
    hidden_size = 64 * depth
    return LMConfig(
        name=f"d{depth}",
        vocab_size=vocab_size,
        context_length=context_length,
        hidden_size=hidden_size,
        intermediate_size=int(hidden_size * 3.5),
        num_hidden_layers=depth,
        num_attention_heads=hidden_size // 64,
        num_key_value_heads=hidden_size // 64,
        head_dim=64,
    )


MODEL_CONFIGS = {f"d{depth}": depth_model_config(depth) for depth in DEPTHS}


def resolve_model_config(
    model_name: str | None = None,
    model_config: LMConfig | None = None,
) -> LMConfig:
    if model_config is not None:
        return model_config
    if model_name is None:
        raise ValueError("Either model_name or model_config must be provided.")
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model_name={model_name!r}. Expected {sorted(MODEL_CONFIGS)}."
        )
    return MODEL_CONFIGS[model_name]
