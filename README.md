# DataPilot V1

DataPilot is a local, runnable data analysis agent web application. Users upload a
CSV/XLSX dataset, ask natural-language questions, and a LangGraph agent autonomously
calls data tools to produce tables, ECharts visualizations, and a final report.

## Architecture

```
Frontend (Next.js + TypeScript + ECharts)
    │  REST /api
    ▼
Backend (FastAPI)
    │
    ▼
LangGraph Agent
 profile → planner → analyst ↔ tools → reviewer → final
    │
    ├── Tools (Pydantic validated)
    │     inspect_dataset, query_dataset, calculate_statistics,
    │     get_dimension_values, create_chart
    │
    └── Data layer (Pandas + DuckDB read-only)
```

## LangGraph workflow

```
profile → planner → analyst
                      │  ▲
          tool calls? │  │ tool results
                      ▼  │
                     tools
                      │
                      ▼
                   reviewer ──REVISE (≤ max_revisions)──→ analyst
                      │
                      │ PASS
                      ▼
                    final
```

The analyst is an LLM agent that selects tools dynamically. No fixed tool-calling
sequence is hardcoded. The reviewer returns a structured `PASS`/`REVISE` verdict and
reason; a conditional edge sends `REVISE` back to the analyst until `max_revisions`.

Implementation note: the profile stage is registered in LangGraph as the node
`profile_dataset` because LangGraph (>= 0.2) forbids node names that collide with
state keys (the state key is `profile`).

## Tool list

| Tool | Purpose |
| --- | --- |
| `inspect_dataset` | Show dataset schema, missing values, and preview rows |
| `query_dataset` | Read-only DuckDB SQL over the uploaded table (`dataset`) |
| `calculate_statistics` | Descriptive stats for a column |
| `get_dimension_values` | Top unique values / counts for a categorical column |
| `create_chart` | Build an ECharts-compatible option (bar/line/pie/scatter) |

All tools use Pydantic `args_schema` for parameter validation. `query_dataset`
rejects modification keywords and multiple statements.

## Repository layout

```
backend/
  main.py              FastAPI app
  config.py            Environment config
  schemas.py           API schemas
  data/store.py        In-memory dataset store
  tools/               Five data tools + registry
  agent/               LangGraph state, nodes, prompts, graph
  tests/               Pytest tests
frontend/
  app/                 Next.js App Router pages
  components/          Chat, preview, timeline, table, chart, report
  lib/                 API client and TypeScript types
sample.csv
requirements.txt
.env.example
```

## Getting started

### 1. Backend

```bash
cd DataPilot
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env: either option works — DeepSeek or any OpenAI-compatible endpoint.
uvicorn backend.main:app --reload --port 8000
```

### LLM providers

The agent talks to any **OpenAI-compatible** API through LangChain `ChatOpenAI`.
No OpenAI key required — DeepSeek works out of the box:

```dotenv
# DeepSeek (only the key is required; endpoint and model auto-fill)
DEEPSEEK_API_KEY=sk-xxxx
# DEEPSEEK_MODEL=deepseek-chat            # default; supports tool calling
# DEEPSEEK_BASE_URL=https://api.deepseek.com  # auto-filled

# or OpenAI:
# OPENAI_API_KEY=sk-xxxx
# OPENAI_MODEL=gpt-4o-mini
```

`DEEPSEEK_*` takes precedence when both are set. For the analyst's autonomous
tool selection, use a model with function calling support (e.g.
`deepseek-chat`); reasoning-only models such as `deepseek-reasoner` may not
support tool calls.

No API key at all? Set `DATAPILOT_MOCK_LLM=true` in `.env` (or the environment) to run
the full workflow — tools, charts, revision loop — with a deterministic scripted LLM so you
can demo the UI without any key. The real analyst path is used as soon as a key is set.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. Upload `sample.csv`, then ask e.g.
“What are total sales by region and category?”

On Windows you can also use `start_backend.bat` and `start_frontend.bat` in two terminals.

### 3. Tests / checks

```bash
# Backend
pytest backend/tests -q

# Frontend
cd frontend
npm run lint
npm run typecheck
npm run build
```

## Configuration

All secrets are read from environment variables (see `.env.example`). No API keys are
committed. Either `DEEPSEEK_API_KEY` or `OPENAI_API_KEY` is required for the autonomous
LLM analyst/reviewer; the workflow can still start without one but will return a message
explaining that the LLM is not configured (or use `DATAPILOT_MOCK_LLM=true` for a
keyless demo).

## Known limitations

- In-memory dataset storage: data is lost when the backend restarts.
- No login, permissions, multi-tenancy, RAG, vector DB, MCP, Redis, or complex DB.
- Designed for local demos and moderate-size files.
- The quality of analysis depends on the configured LLM.
