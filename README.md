# LLM Structured Evaluation Engine

A FastAPI service that turns a rubric and a stream of programming events into a reviewable score. Each dimension carries its rubric level, rationale and a quotation a reviewer can trace to the submitted evidence. The repository includes a synthetic case, a deterministic offline model and a local chat-model adapter.

## Why this exists

A grader may return well-formed JSON and still cite an event from the wrong dimension. A local model can time out midway through an evaluation. Two reviewers can reach different decisions at the same time. This example makes each failure visible at the API boundary and keeps the evidence used for a decision alongside its outcome.

## Architecture

```mermaid
flowchart TD
    A[Rubric and programming events] --> B{Input and evidence checks}
    B -->|Missing observations| M[Insufficient evidence]
    B -->|Complete coverage| C[Build prompt and JSON Schema]
    C --> D[Mock or local model router]
    D --> V{Parse and ground each dimension}
    V -->|Repair or fallback within budget| D
    V -->|Valid| T[Compute weighted score]
    D -->|Routes exhausted| F[503 with attempt history]
    T --> P[Pending review]
    P --> S[(SQLite)]
    M --> S
    S --> H[Human checks evidence and records decision]
```

The server calculates `sum(weight × level / 4)`. Weights must total 100. For example, two 50-point dimensions at levels 3 and 4 yield **87.5**. The model supplies the levels. The API owns the arithmetic and rejects unknown dimensions, fabricated quotations and conflicting source locations. A matching quote establishes where a claim points. A reviewer judges whether the quote supports the conclusion.

## Quick start

Use Python 3.12. Run the following from a terminal on macOS or Linux.

```sh
git clone https://github.com/Zeuss212/llm-structured-eval-engine.git
cd llm-structured-eval-engine
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo
python -m pytest -q
```

The demo starts with two synthetic observations, prints the cited text, submits a simulated review and reads the decision back from a temporary database. Mock assigns level 2 to each observed dimension, so the fixture yields **50/100**. That fixed value makes the data flow reproducible. It carries no educational interpretation.

### Try the HTTP API

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, submit the fixture and approve the proposal after inspecting its anchors.

```sh
record=$(curl --fail --silent http://127.0.0.1:8000/api/v1/evaluate \
  -H 'Content-Type: application/json' --data-binary @examples/sample_behavior.json)
echo "$record" | python3 -m json.tool
id=$(echo "$record" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl --fail "http://127.0.0.1:8000/api/v1/evaluations/$id/review" \
  -H 'Content-Type: application/json' \
  -d '{"action":"approve","reviewer":"demo-reviewer","reason":"Checked the cited synthetic events."}'
curl --fail "http://127.0.0.1:8000/api/v1/evaluations/$id"
```

Interactive API documentation is served at `/docs`. The server uses `data/evaluations.sqlite3` by default. Set `EVAL_DB` to select another file. Each successful submission creates a distinct evaluation ID and returns its URL in the `Location` header. Save that URL to retrieve the record. If the HTTP reply is lost before the client receives the ID, the first submission may already be stored. Submitting the same payload again creates a separate evaluation.

### Docker

```sh
docker build -t structured-eval .
docker run --rm -p 127.0.0.1:8000:8000 -v eval-data:/srv/data structured-eval
```

The container runs the same HTTP API as a non-root user. The named volume retains completed reviews across container restarts.

## Decisions and failure behavior

| Condition | Observable result |
| --- | --- |
| Weights do not sum to 100, an event ID repeats, or input fields violate the schema | HTTP 422 before model routing |
| A required dimension has no events | A stored `insufficient_evidence` record lists the missing dimensions and has a null score |
| Model JSON or an evidence anchor fails validation | The router issues a bounded repair request and can fall back to the secondary model |
| All eight per-process evaluation slots are occupied for 250 ms | HTTP 429 with a one-second retry hint |
| Temporary provider failure | Bounded retry with backoff, followed by the configured secondary route when available |
| No route produces a valid assessment | HTTP 503 with sanitized attempt outcomes |
| A reviewer approves or rejects a pending score | The transaction records the reviewer, reason, timestamp and terminal state |
| Two reviewers race or someone approves a record with missing evidence | HTTP 409 for the conflicting transition |

A record with insufficient evidence can be rejected. To add observations, submit a new evaluation so the original record retains its input. Both terminal states preserve the model proposal for audit. Read `mode` and `attempts` on the saved record to see the evaluation mode, route, outcome and requested local model ID for each attempt. Older records return null for metadata they did not capture. A new record with insufficient evidence has null mode and empty attempts. Offline mock attempts have a null model ID. SQLite serializes the state check and write in one transaction.

## Optional local model

Start a local runtime that serves chat completions and load a model there. Set `EVAL_MODE=local`, `EVAL_PRIMARY_MODEL` to its installed model ID, and optionally `EVAL_SECONDARY_MODEL` to another installed model ID. Both routes use `EVAL_ENDPOINT`, which defaults to `http://127.0.0.1:11434/v1/chat/completions`. Loopback HTTP is the supported transport. For a model running on your host, run the Python service directly on that host.

Each provider attempt has a ten-second deadline. A route gets up to three attempts, with transient-error delays of 250 and 500 ms. Both routes share a six-attempt budget. When HTTP 404 explicitly identifies the requested model as missing (`model_not_found` or the message `model '<requested ID>' not found`), the router records that outcome and immediately tries the configured secondary. With no available route, it returns HTTP 503 and the attempt history. Authentication errors, generic endpoint 404s and other rejected requests stop routing immediately.

The test suite exercises the routing and validation contracts with controlled responses. Model quality, teacher calibration, and production throughput require separate evaluation. The API is intended for localhost with synthetic inputs. A shared deployment would also need authenticated reviewer identities, authorization, retention controls and load testing.

## Repository map

```text
app/
  main.py                 FastAPI routes, response contracts and lifecycle
  schemas.py              Rubric, event and assessment models, grounding and scoring
  context_builder.py      Frozen rubric, event payload and repair messages
  llm_client.py           Offline model, local HTTP adapter and routing policy
  store.py                SQLite snapshots and atomic review transitions
examples/sample_behavior.json   Synthetic rubric and programming events
scripts/demo.py                 Offline submission-to-review walkthrough
tests/                          Contract, router and API integration tests
.github/workflows/test.yml      Python 3.12 tests and demo on each push or PR
Dockerfile                      Non-root HTTP service
requirements.txt                Pinned Python dependencies
```

Released under the [MIT License](LICENSE).
