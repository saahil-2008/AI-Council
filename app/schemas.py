from pydantic import BaseModel, Field


class DebateRequest(BaseModel):
    conflict: str = Field(min_length=1)

class DebateResponse(BaseModel):
    score_for: int
    score_against: int
    rulings: list[dict[str, str]]
    verdict: str


class DebateSummary(BaseModel):
    conflict: str = Field(min_length=1)
    score_for: int = Field(ge=0)
    score_against: int = Field(ge=0)
    verdict: str
    created_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


class HistoryEntry(DebateSummary):
    id: int


class SavedDebate(DebateResponse):
    id: int
