"""End-to-end API tests for DataPilot upload and analyze flow."""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import backend.agent.nodes as nodes
from backend.agent.nodes import ReviewVerdict
from backend.data.store import store
from backend.main import app

REVIEWER_MARKER = "strict data analysis reviewer"


class FatalInterrupt(BaseException):
    """Simulates a hard mid-run interruption at the API level."""


class CrashingFakeLLM:
    """Like FakeLLM but hard-crashes on the 3rd analyst call (checkpoint test)."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        self.analyst_calls = 0
        self.crash_on_call = 3

    def invoke(self, messages):
        text = "\n".join(
            getattr(message, "content", "") or "" for message in messages
        )
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect dataset\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if REVIEWER_MARKER in text.lower():
            return ReviewVerdict(verdict="PASS", reason="Analysis is sufficient")

        self.analyst_calls += 1
        if self.crash_on_call is not None and self.analyst_calls == self.crash_on_call:
            raise FatalInterrupt("simulated hard crash mid-run")
        if self.analyst_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_dataset",
                        "args": {"dataset_id": self.dataset_id, "max_rows": 5},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        # Keep requesting tools so the run is still in progress when it crashes.
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "query_dataset",
                    "args": {
                        "dataset_id": self.dataset_id,
                        "sql": "SELECT region, SUM(sales) AS total FROM dataset GROUP BY region",
                    },
                    "id": "call_2",
                    "type": "tool_call",
                }
            ],
        )

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self


class FakeLLM:
    """A small scripted LLM that exercises the analyst↔tools loop over HTTP."""

    def __init__(self, dataset_id: str):
        self.dataset_id = dataset_id
        self.analyst_calls = 0

    def invoke(self, messages):
        text = "\n".join(
            getattr(message, "content", "") or "" for message in messages
        )
        if "Profile this dataset" in text:
            return AIMessage(content="Dataset profile summary")
        if "Create the plan" in text:
            return AIMessage(content="1. Inspect dataset\n2. Summarize")
        if "Write the final report" in text:
            return AIMessage(content="Final report generated")
        if "reviewer" in text.lower() or "evaluate" in text.lower():
            return ReviewVerdict(verdict="PASS", reason="Analysis is sufficient")

        self.analyst_calls += 1
        if self.analyst_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_dataset",
                        "args": {"dataset_id": self.dataset_id, "max_rows": 5},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="The dataset shows expected patterns.")

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self


@pytest.fixture()
def client():
    store._datasets.clear()
    test_client = TestClient(app)
    yield test_client
    test_client.close()
    store._datasets.clear()


def test_upload_and_analyze_end_to_end(client, monkeypatch):
    csv_bytes = b"region,sales\nEast,10\nWest,20\n"
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    assert upload.status_code == 200
    payload = upload.json()
    dataset_id = payload["dataset_id"]
    assert payload["row_count"] == 2

    fake_llm = FakeLLM(dataset_id)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: fake_llm)

    response = client.post(
        "/api/analyze",
        json={"question": "What are sales by region?", "dataset_id": dataset_id},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["final_report"]
    assert data["review"] == "PASS"
    assert any(record["tool"] == "inspect_dataset" for record in data["tool_calls"])


def test_analyze_stream_emits_sse_events(client, monkeypatch):
    csv_bytes = b"region,sales\nEast,10\nWest,20\n"
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    dataset_id = upload.json()["dataset_id"]

    fake_llm = FakeLLM(dataset_id)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: fake_llm)

    response = client.post(
        "/api/analyze/stream",
        json={"question": "What are sales by region?", "dataset_id": dataset_id},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))

    assert any(event["type"] == "tool_call" and event["tool"] == "inspect_dataset" for event in events)
    assert any(event["type"] == "review" and event["review"] == "PASS" for event in events)

    done_events = [event for event in events if event["type"] == "done"]
    assert len(done_events) == 1
    payload = done_events[0]["payload"]
    assert payload["final_report"]
    assert any(record["tool"] == "inspect_dataset" for record in payload["tool_calls"])
    assert not any(event["type"] == "error" for event in events)

    # Streamed tool_call events must match the final payload exactly (no duplicates).
    streamed = [event for event in events if event["type"] == "tool_call"]
    assert [event["tool"] for event in streamed] == [
        record["tool"] for record in payload["tool_calls"]
    ]
    assert len(streamed) == len(payload["tool_calls"])

    # V1.1: tool_call events carry full tracing metadata.
    first = streamed[0]
    assert first["call_id"] == "call_1"
    assert first["sequence"] == 1
    assert isinstance(first["duration_ms"], int)
    assert first["error"] is None
    assert payload["thread_id"]


def test_analyze_with_thread_id_and_thread_snapshot(client, monkeypatch):
    csv_bytes = b"region,sales\nEast,10\nWest,20\n"
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    dataset_id = upload.json()["dataset_id"]

    fake_llm = FakeLLM(dataset_id)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: fake_llm)

    response = client.post(
        "/api/analyze",
        json={
            "question": "What are sales by region?",
            "dataset_id": dataset_id,
            "thread_id": "api-thread-1",
        },
    )
    assert response.status_code == 200
    assert response.json()["thread_id"] == "api-thread-1"

    snapshot = client.get("/api/threads/api-thread-1")
    assert snapshot.status_code == 200
    data = snapshot.json()
    assert data["thread_id"] == "api-thread-1"
    assert data["completed"] is True
    assert data["next_nodes"] == []
    assert data["state"]["question"] == "What are sales by region?"


def test_thread_snapshot_404_for_unknown_thread(client):
    assert client.get("/api/threads/nope").status_code == 404
    assert client.post("/api/threads/nope/resume").status_code == 404


def test_resume_endpoint_completes_interrupted_run(client, monkeypatch):
    csv_bytes = b"region,sales\nEast,10\nWest,20\n"
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    dataset_id = upload.json()["dataset_id"]

    llm = CrashingFakeLLM(dataset_id)
    monkeypatch.setattr(nodes, "get_llm", lambda run_id=None: llm)

    # The first attempt crashes mid-run (after 2 tool calls).
    with pytest.raises(FatalInterrupt):
        client.post(
            "/api/analyze",
            json={
                "question": "What are sales by region?",
                "dataset_id": dataset_id,
                "thread_id": "api-thread-crash",
            },
        )

    snapshot = client.get("/api/threads/api-thread-crash")
    assert snapshot.status_code == 200
    assert snapshot.json()["completed"] is False
    assert len(snapshot.json()["state"]["tool_calls"]) == 2

    # The interrupted thread resumes from its checkpoint and completes.
    llm.crash_on_call = None
    resume = client.post("/api/threads/api-thread-crash/resume")
    assert resume.status_code == 200
    payload = resume.json()
    assert payload["review"] == "PASS"
    assert payload["final_report"]
    assert payload["thread_id"] == "api-thread-crash"
    assert len(payload["tool_calls"]) >= 2

    assert client.get("/api/threads/api-thread-crash").json()["completed"] is True
