from fastapi import APIRouter
from app.schemas import DebateRequest, DebateResponse
from agents import graph

router = APIRouter()

@router.post("/debate", response_model=DebateResponse)
def start_debate(request: DebateRequest):

    initial_state = {
        "conflict": request.conflict,
        "messages": [],
        "score_for": 0,
        "score_against": 0,
        "rulings": [],
        "verdict": ""
    }

    result = graph.invoke(
        initial_state,
        {"recursion_limit": 60}
    )

    return result