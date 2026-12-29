from pydantic import BaseModel, Field


class DebateRequest(BaseModel):
    conflict: str = Field(min_length=1)

class DebateResponse(BaseModel):
    score_for: int
    score_against: int
    rulings: list[dict[str, str]]
    verdict: str

