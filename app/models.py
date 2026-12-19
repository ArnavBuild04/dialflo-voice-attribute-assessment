"""The /analyze response contract.

You only need to implement ONE attribute (gender, age_bracket, or language).
Leave the others at their default "unknown". `audio_quality` should reflect whether
the clip was clean enough to trust the prediction.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Attribute(BaseModel):
    prediction: str = "unknown"
    confidence: float = 0.0


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: Attribute = Field(default_factory=Attribute)
    age_bracket: Attribute = Field(default_factory=Attribute)
    language: Attribute = Field(default_factory=Attribute)
    processing_ms: int = 0
    audio_quality: str = "insufficient"  # good | degraded | insufficient


class WsAnalyzeResponse(AnalyzeResponse):
    final: bool = False
