@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
) else (
    python -m uvicorn backend.main:app --reload --port 8000
)
