"""API contracts (Pydantic v2). A bad payload is rejected with HTTP 422 before the model ever runs."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

# 28 identical PCA fields, generated instead of written out by hand. The +/-1000 bound is far outside
# anything seen in training (about -114 to +121) and only catches corrupt values.
_PCA_FIELDS = {
    f"V{i}": (float, Field(ge=-1000, le=1000, allow_inf_nan=False, description=f"PCA component {i}"))
    for i in range(1, 29)
}

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),   # unknown fields are an error, not silently ignored
    transaction_id=(str | None, Field(default=None, max_length=64)),
    Amount=(float, Field(ge=0, le=1_000_000, allow_inf_nan=False, description="amount in EUR")),
    **_PCA_FIELDS,
)


class Prediction(BaseModel):
    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool
    decision: Literal["approve", "review"]
    threshold: float
    model_version: str
    fallback: bool = False   # True = the model could not score and the rule-based fallback answered
