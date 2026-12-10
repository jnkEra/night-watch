# Night Watch — Byte City Bank real-time rule engine

RUET CSE Fest 2K27 · BYTE CITY AI Hackathon · Mission 01.

## Endpoints
- `GET /health` → `{"status":"ok"}`
- `POST /decide` → one event in, one decision out (synchronous)

## How it works
- **Per-night state** (`Session`): balances, holds, freezes, hourly hold capacity, confirmed-fraud payees, full event history. Nights are fully isolated.
- **Ordering**: events are buffered by `seq` and processed strictly in order. A missing seq is waited for `gap_timeout_ms`, then given up; a late copy gets `409 STALE_SEQ`.
- **Idempotency**: every response is stored by seq; duplicates get the identical answer; a different payload gets `409 PAYLOAD_MISMATCH`.
- **Concurrency**: one asyncio lock per night, so a rush of requests on one account can never overspend it.
- **Pipeline** (Problem Statement §10.2): money-in → frozen → funds → rules → hold capacity → freeze → apply.
- **Rule compiler** (`compiler.py`): each English rule text is turned into an exact JSON rule by an LLM with the full keyword table and the desk's speaking conventions in its prompt. Results are validated and cached by text hash; RULES_UPDATE texts start compiling the moment they arrive.
- **Features** (`features.py`): every fact and feature of the keyword table, computed from the night's history with exact windows, keys, filters and missing-value semantics; strict-typed operators.

## Run locally
```
pip install -r requirements.txt
export LLM_PROVIDER=gemini LLM_API_KEY=...   # or openai / groq / anthropic / openrouter
uvicorn app:app --port 8000 --workers 1
python replay.py Night_Watch_Night_0.json
```
Must run with **one worker** (state is in memory).
