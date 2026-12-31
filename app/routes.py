import json
import logging

from fastapi.responses import StreamingResponse
from fastapi import APIRouter, Header, HTTPException, Response
from app import database
from app.schemas import DebateRequest, DebateResponse, DebateSummary, HistoryEntry, SavedDebate
from agents import graph

router = APIRouter()

@router.post("/debate", response_model=SavedDebate)
def start_debate(request: DebateRequest, accept: str = Header("")):

    initial_state = {
        "conflict": request.conflict,
        "messages": [],
        "score_for": 0,
        "score_against": 0,
        "rulings": [],
        "verdict": ""
    }

    if "application/x-ndjson" in accept:
        return StreamingResponse(
            stream_debate(initial_state),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )

    result = graph.invoke(initial_state, {"recursion_limit": 60})
    return save_result(request.conflict, result)


def event(kind, **fields):
    return json.dumps({"type": kind, **fields}) + "\n"


def stream_debate(initial_state):
    yield event("research")
    result = None
    stage = "research"
    try:
        config = {"recursion_limit": 60, "configurable": {"live_text": True}}
        for mode, updates in graph.stream(initial_state, config, stream_mode=["custom", "updates"]):
            if mode == "custom":
                yield event("delta", **updates)
                continue
            for stage, update in updates.items():
                if stage in ("case_for", "case_against"):
                    yield event(stage, text=update[stage])
                elif stage == "judge":
                    result = update
                    yield event("ruling", ruling=result["rulings"][-1],
                                score_for=result["score_for"], score_against=result["score_against"])
        if not result or not result.get("verdict"):
            raise ValueError("Missing final verdict")
        stage = "save"
        saved = save_result(initial_state["conflict"], result)
        yield event("complete", data=saved)
    except Exception as exc:
        # Headers have already been sent. Keep provider details out of the stream.
        logging.error("Debate stream failed after stage %s (%s)", stage, type(exc).__name__)
        yield event("error")


def save_result(conflict, result):
    debate = DebateResponse.model_validate(result)
    data = debate.model_dump()
    debate_id = database.save_debate(conflict, data)
    return {**data, "id": debate_id}


@router.get("/history", response_model=list[HistoryEntry])
def history(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return database.get_history()


@router.delete("/history/{debate_id}", status_code=204)
def remove_debate(debate_id: int):
    if not database.delete_debate(debate_id):
        raise HTTPException(status_code=404, detail="Debate not found")

