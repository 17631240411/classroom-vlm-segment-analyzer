from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


class Evidence(BaseModel):
    time: str
    description: str
    region_hint: Optional[str] = None
    fuzzy_time: Optional[str] = None


class EngagementFinding(BaseModel):
    who: Optional[str] = None
    behavior: str
    duration_estimate: Optional[str] = None
    confidence: float


class InferenceItem(BaseModel):
    hypothesis: str
    support_evidence_ids: List[int]
    confidence: float


class ModelMeta(BaseModel):
    provider: str
    model: str
    input_mode: str
    latency_ms: int
    retries: int


class SegmentAnalysis(BaseModel):
    model_config = ConfigDict(extra="allow")

    summary: str
    segment_id: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    observations: List[str] = Field(default_factory=list)
    evidence: List[Evidence] = Field(default_factory=list)
    student_engagement_findings: List[EngagementFinding] = Field(default_factory=list)
    teacher_activity: List[str] = Field(default_factory=list)
    inferences: List[InferenceItem] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    uncertainty: List[str] = Field(default_factory=list)
    model_meta: Optional[ModelMeta] = None
