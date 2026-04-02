from pydantic import BaseModel, Field, confloat
from typing import List, Optional


class TriageDecision(BaseModel):
    assignment_group: str
    service_offering: str
    priority: str
    impact: str


class TriageOutput(BaseModel):
    ticket_id: str

    triage_decision: TriageDecision

    clarifying_questions: List[str] = Field(
        alias="clarifying questions"
    )

    recommended_actions: List[str]

    confidence: confloat(ge=0, le=1)

    # Injected later, so optional
    time_to_respond: Optional[str] = None

    reasoning_summary: str

    class Config:
        populate_by_name = True
