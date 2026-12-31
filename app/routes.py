import hmac
import os
import time
import json
import logging

from fastapi.responses import StreamingResponse
from fastapi import APIRouter, Header, HTTPException, Response
from app import database
from app.schemas import DebateRequest, DebateResponse, DebateSummary, HistoryEntry, SavedDebate
from agents import after_judge, graph

router = APIRouter()

class StreamRequest(DebateRequest):
    stepped: bool = False
    checkpoint: str | None = None


# A serverless request can land on a different machine each round. Carry only
# this debate's state, signed so the client cannot alter scores or research.
def signature(payload: str) -> str:
    secret = os.getenv("COUNCIL_SIGNING_KEY")
    key = secret.encode() if secret else hmac.digest(
        os.environ["AICREDITS_API_KEY"].encode(), b"ai-council/checkpoint/v1", "sha256"
    )
    return hmac.digest(key, payload.encode(), "sha256").hex()


def checkpoint(state):
    fields = ("conflict", "rulings", "score_for", "score_against", "followups",
              "for_research", "against_research", "for_query", "against_query")
    payload = json.dumps({"expires": time.time() + 3600,
                          "state": {k: state[k] for k in fields if k in state}},
                         ensure_ascii=False, separators=(",", ":"))
    return signature(payload) + "." + payload


def restore(token, conflict):
    tag, _, payload = token.partition(".")
    if not tag.isascii() or not hmac.compare_digest(tag, signature(payload)):
        raise HTTPException(400, "Invalid checkpoint")
    data = json.loads(payload)
    if data["expires"] < time.time() or data["state"]["conflict"] != conflict:
        raise HTTPException(400, "Expired or mismatched checkpoint")
    return data["state"]


@router.post("/debate", response_model=SavedDebate)
def start_debate(request: StreamRequest, accept: str = Header("")):

    initial_state = {
        "conflict": request.conflict,
        "messages": [],
        "score_for": 0,
        "score_against": 0,
        "rulings": [],
        "verdict": ""
    }

    if request.checkpoint:
        if not request.stepped or "application/x-ndjson" not in accept:
            raise HTTPException(400, "Checkpoint requires a stepped stream")
        initial_state.update(restore(request.checkpoint, request.conflict))

    if "application/x-ndjson" in accept:
        return StreamingResponse(
            stream_debate(initial_state, request.stepped),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )

    result = graph.invoke(initial_state, {"recursion_limit": 60})
    return save_result(request.conflict, result)


def event(kind, **fields):
    return json.dumps({"type": kind, **fields}) + "\n"


def stream_debate(initial_state, stepped=False):
    result = dict(initial_state)
    if not result["rulings"]:
        yield event("research")
    elif after_judge(result) == "final_verdict":
        yield event("finalizing")
    stage = "research"
    try:
        config = {"recursion_limit": 60, "configurable": {"live_text": True}}
        for mode, updates in graph.stream(
            initial_state, config, stream_mode=["custom", "updates"],
            interrupt_after=["judge"] if stepped else None,
        ):
            if mode == "custom":
                yield event("delta", **updates)
                continue
            for stage, update in updates.items():
                if stage == "__interrupt__":
                    continue
                result.update(update)
                if stage in ("case_for", "case_against"):
                    yield event(stage, text=update[stage])
                elif stage == "judge":
                    yield event("ruling", ruling=result["rulings"][-1],
                                next_round=len(result["rulings"]) + 1 if after_judge(result) == "case_for" else None,
                                score_for=result["score_for"], score_against=result["score_against"])
        if stepped and not result.get("verdict") and len(result["rulings"]) == len(initial_state["rulings"]) + 1:
            yield event("continue", checkpoint=checkpoint(result))
            return
        if not result.get("verdict"):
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

