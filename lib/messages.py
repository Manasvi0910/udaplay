from typing import Any, Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

    def to_openai(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class TraceStep(BaseModel):
    """One step of the agent's state machine, surfaced for transparency."""

    state: str
    detail: str
    data: dict[str, Any] | None = None


class AgentResponse(BaseModel):
    query: str
    answer: str
    confidence: str
    source: Literal["internal", "web"]
    citations: list[str] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
