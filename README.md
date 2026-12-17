@"
# Pydantic AI Agent Lab

Practical Python portfolio showcasing reliable, cost-bounded AI agent engineering patterns using **Python 3.12**, **`uv`**, **`pydantic-ai`**, **Gemini** (via `FallbackModel`), and **SQLite**.

## Architecture & Engineering Patterns
- **Deterministic Tool Execution (`@agent.tool_plain`):** Offloads exact arithmetic and local file retrieval to Python functions rather than relying on model guesswork.
- **Typed Output Contracts (`output_type`):** Enforces structured Pydantic schemas, including explicit grounding flags (`is_grounded`) and source citations (`sources`) so the agent abstains cleanly when local notes do not cover a question.
- **Guardrails & Resilience:** Uses `UsageLimits` (request, tool-call, and token caps), `ModelSettings(request_timeout=...)`, and `FallbackModel` to keep execution predictable under rate limits or transient model spikes.
- **Persistent Run Telemetry (`db.py` + SQLite):** Logs prompts, structured outputs, grounding status, latency, request/tool counts, and token usage to a local SQLite database (`agent_runs.db`, ignored via `*.db`).
- **Automated Evaluation Harness (`evals/`):** Runs JSONL test cases (`eval_cases.jsonl`) against the agent to verify grounding accuracy, expected citations, abstention behavior, tool usage, and latency thresholds.

## Project Structure
- `task1_tool_agent.py` — Tool-calling agent with structured output, `UsageLimits`, and `FallbackModel`.
- `task2_grounded_agent.py` — Local Markdown/text retrieval (`search_local_notes`), strict citation/abstention schema, request timeout, and SQLite logging.
- `db.py` — SQLite schema initialization and run telemetry logger.
- `notes/` — Local reference documents searched by Task 2.
- `evals/eval_cases.jsonl` — Grounded and out-of-scope evaluation prompts.
- `evals/run_evals.py` — Automated test runner and summary reporter.

## Quick Start
```powershell
uv sync
# Add GEMINI_API_KEY (or GOOGLE_API_KEY) to a local .env file
uv run python task2_grounded_agent.py
uv run python evals\run_evals.py
"@ | Set-Content -Path README.md -Encoding utf8