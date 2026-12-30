from fastapi import APIRouter, HTTPException, Response
from app import database
from app.schemas import DebateRequest, DebateResponse, DebateSummary, HistoryEntry, SavedDebate
from agents import graph

router = APIRouter()

@router.post("/debate", response_model=SavedDebate)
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

    debate = DebateResponse.model_validate(result)
    data = debate.model_dump()
    debate_id = database.save_debate(request.conflict, data)
    return {**data, "id": debate_id}


@router.get("/history", response_model=list[HistoryEntry])
def history(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return database.get_history()


@router.delete("/history/{debate_id}", status_code=204)
def remove_debate(debate_id: int):
    if not database.delete_debate(debate_id):
        raise HTTPException(status_code=404, detail="Debate not found")


@router.post("/history/import")
def import_history(items: list[DebateSummary]):
    return {"imported": database.import_summaries(items)}
