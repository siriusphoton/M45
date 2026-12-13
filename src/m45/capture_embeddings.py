from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

_FLOAT32_MAX = 3.4028234663852886e38
_FLOAT32_HALF_MIN_SUBNORMAL = 2.0**-150

type _EmbeddingCoordinate = Annotated[
    float, Field(strict=True, allow_inf_nan=False, ge=-_FLOAT32_MAX, le=_FLOAT32_MAX)
]


def _nonzero_float32(values: list[float]) -> list[float]:
    if not any(abs(value) > _FLOAT32_HALF_MIN_SUBNORMAL for value in values):
        raise ValueError("embedding vector must contain a nonzero float32 coordinate")
    return values


type EmbeddingVector = Annotated[
    list[_EmbeddingCoordinate],
    Field(min_length=1024, max_length=1024),
    AfterValidator(_nonzero_float32),
]


class EmbeddingIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    api: Literal["openai-compatible"]
    provider: str = Field(min_length=1, max_length=200, pattern=r"\S")
    model: str = Field(min_length=1, max_length=200, pattern=r"\S")
    endpoint_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    dimensions: Literal[1024]
