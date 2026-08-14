"""FastAPI application for DataPilot."""
from __future__ import annotations

import json
import uuid
from typing import Any, Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .agent.graph import (
    get_thread_snapshot,
    resume_agent,
    run_agent,
    stream_agent,
    stream_resume_agent,
)
from .agent.nodes import resolve_review_outcome
from .config import get_cors_origins
from .data.store import DatasetNotFoundError, store
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DatasetPreview,
    HealthResponse,
    ThreadSnapshot,
    ToolCallRecord,
)

app = FastAPI(title="DataPilot API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", datasets=store.list_count())


@app.post("/api/datasets/upload", response_model=DatasetPreview)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetPreview:
    try:
        dataset = store.upload(file.filename or "upload.csv", file.file)
    except Exception as exc:  # noqa: BLE001 - file parsing errors are client errors
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return store.preview(dataset.dataset_id, limit=50)


@app.get("/api/datasets/{dataset_id}", response_model=DatasetPreview)
def get_dataset(dataset_id: str) -> DatasetPreview:
    try:
        return store.preview(dataset_id, limit=50)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def build_analyze_response(
    question: str, dataset_id: str, result: dict[str, Any], thread_id: str | None = None
) -> AnalyzeResponse:
    """Assemble the API response from a finished agent state.

    Review outcome is resolved through ``resolve_review_outcome``: a missing or
    invalid outcome serializes as REVIEW_ERROR, never as a default PASS.
    """
    tool_calls = [ToolCallRecord(**rec) for rec in result.get("tool_calls", [])]
    chart_options: list[dict[str, Any]] = []
    table: dict[str, Any] | None = None
    for rec in tool_calls:
        if rec.tool == "create_chart" and rec.status == "success" and isinstance(rec.result, dict):
            chart_options.append(rec.result)
        if rec.tool == "query_dataset" and rec.status == "success" and isinstance(rec.result, dict) and table is None:
            table = {
                "columns": rec.result.get("columns", []),
                "rows": rec.result.get("rows", []),
            }

    review, review_reason = resolve_review_outcome(result)
    return AnalyzeResponse(
        question=question,
        dataset_id=dataset_id,
        thread_id=thread_id or result.get("thread_id", ""),
        profile=result.get("profile", ""),
        plan=result.get("plan", ""),
        analysis=result.get("analysis", ""),
        review=review,
        review_reason=review_reason,
        final_report=result.get("final_report", ""),
        tool_calls=tool_calls,
        chart_options=chart_options,
        table=table,
    )


def _thread_input_mismatch(thread_id: str, snapshot: dict[str, Any], question: str, dataset_id: str) -> bool:
    """True when resuming would silently swap the request metadata for the old run's.

    Only unfinished threads are checked: completed threads are restarted fresh
    by /api/analyze and may legitimately receive new inputs.
    """
    if snapshot["completed"]:
        return False
    checkpoint_question = snapshot["state"].get("question")
    checkpoint_dataset = snapshot["state"].get("dataset_id")
    return checkpoint_question != question or checkpoint_dataset != dataset_id


def _mismatch_error(thread_id: str, snapshot: dict[str, Any]) -> HTTPException:
    state = snapshot["state"]
    return HTTPException(
        status_code=409,
        detail={
            "code": "THREAD_INPUT_MISMATCH",
            "message": (
                f"Thread {thread_id!r} has an unfinished checkpoint for question "
                f"{state.get('question')!r} / dataset {state.get('dataset_id')!r}; "
                "resume requires the same question and dataset_id."
            ),
        },
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    thread_id = req.thread_id or uuid.uuid4().hex
    try:
        snapshot = get_thread_snapshot(thread_id) if req.thread_id else None
        if snapshot is not None and not snapshot["completed"]:
            # Resume only when the request matches the checkpoint's canonical
            # inputs; otherwise reject explicitly instead of resuming the old
            # run while echoing the new request's metadata.
            if _thread_input_mismatch(thread_id, snapshot, req.question, req.dataset_id):
                raise _mismatch_error(thread_id, snapshot)
            result = resume_agent(thread_id)
        else:
            result = run_agent(req.question, req.dataset_id, thread_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - return a readable API error
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    return build_analyze_response(req.question, req.dataset_id, result, thread_id)


@app.get("/api/threads/{thread_id}", response_model=ThreadSnapshot)
def get_thread(thread_id: str) -> ThreadSnapshot:
    """Checkpoint snapshot for a thread (V1.1): status + full agent state."""
    snapshot = get_thread_snapshot(thread_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"No checkpoint found for thread {thread_id!r}")
    return ThreadSnapshot(**snapshot)


@app.post("/api/threads/{thread_id}/resume", response_model=AnalyzeResponse)
def resume_thread(thread_id: str) -> AnalyzeResponse:
    """Resume an interrupted thread from its last checkpoint (V1.1)."""
    snapshot = get_thread_snapshot(thread_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"No checkpoint found for thread {thread_id!r}")
    try:
        result = resume_agent(thread_id)
    except Exception as exc:  # noqa: BLE001 - readable resume error
        raise HTTPException(status_code=500, detail=f"Resume failed: {exc}") from exc
    state = snapshot["state"]
    return build_analyze_response(
        state.get("question", ""), state.get("dataset_id", ""), result, thread_id
    )


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _tool_call_event(rec: dict[str, Any]) -> str:
    return _sse(
        {
            "type": "tool_call",
            "tool": rec["tool"],
            "args": rec.get("args", {}),
            "status": rec.get("status", "success"),
            "result": rec.get("result"),
            "call_id": rec.get("call_id", ""),
            "sequence": rec.get("sequence", 0),
            "duration_ms": rec.get("duration_ms", 0),
            "error": rec.get("error"),
        }
    )


def _analyze_events(question: str, dataset_id: str, thread_id: str | None) -> Iterator[str]:
    """Run the agent and stream SSE events: tool_call / review / done / error.

    With an explicit ``thread_id`` that already has an UNFINISHED checkpoint,
    the run resumes from the checkpoint (previously executed tool calls are
    re-emitted from the snapshot, then only the new steps are streamed). A
    resume whose question/dataset_id does not match the checkpoint is rejected
    with a THREAD_INPUT_MISMATCH error event. Completed threads are restarted
    fresh, consistent with ``/api/analyze``.
    """
    state: dict[str, Any] = {}
    emitted_tool_calls = 0
    # Fresh runs still need a stable thread id so the response (and any later
    # resume) can address the checkpoint that this run created.
    thread_id = thread_id or uuid.uuid4().hex
    snapshot = get_thread_snapshot(thread_id)
    resume = snapshot is not None and not snapshot["completed"]
    if resume and _thread_input_mismatch(thread_id, snapshot, question, dataset_id):
        error = _mismatch_error(thread_id, snapshot)
        yield _sse(
            {
                "type": "error",
                "code": error.detail["code"],
                "message": error.detail["message"],
            }
        )
        return
    try:
        if resume:
            assert snapshot is not None
            state.update(snapshot["state"])
            records = state.get("tool_calls") or []
            for rec in records:
                yield _tool_call_event(rec)
            emitted_tool_calls = len(records)
        stream = (
            stream_resume_agent(thread_id)  # type: ignore[arg-type]
            if resume
            else stream_agent(question, dataset_id, thread_id)
        )
        for chunk in stream:
            for node_name, update in chunk.items():
                state.update(update)
                if node_name == "tools":
                    # The tools node returns the full accumulated list (no
                    # reducers in the state schema), so only emit NEW records.
                    records = update.get("tool_calls", [])
                    for rec in records[emitted_tool_calls:]:
                        yield _tool_call_event(rec)
                    emitted_tool_calls = len(records)
                elif node_name == "reviewer":
                    # No default PASS: a reviewer update without a valid review
                    # outcome serializes as REVIEW_ERROR.
                    review, reason = resolve_review_outcome(state)
                    yield _sse({"type": "review", "review": review, "reason": reason})
    except DatasetNotFoundError as exc:
        yield _sse({"type": "error", "message": str(exc)})
        return
    except Exception as exc:  # noqa: BLE001 - stream must not die silently
        yield _sse({"type": "error", "message": f"Analysis failed: {exc}"})
        return

    payload = build_analyze_response(question, dataset_id, state, thread_id)
    yield _sse({"type": "done", "payload": payload.model_dump(mode="json")})


@app.post("/api/analyze/stream")
def analyze_stream(req: AnalyzeRequest) -> StreamingResponse:
    return StreamingResponse(
        _analyze_events(req.question, req.dataset_id, req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
