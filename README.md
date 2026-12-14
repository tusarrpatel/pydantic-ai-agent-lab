# AI Agent Lab (pydantic-ai + Gemini)

Hands-on Python workspace building reliable, cost-bounded AI agent patterns using **Python 3.12**, **uv**, and **pydantic-ai**.

## Key Engineering Patterns
- **Deterministic Tool Execution:** Offloads exact calculations to Python functions (@agent.tool_plain) rather than relying on LLM arithmetic.
- **Typed Output Contracts:** Enforces structured responses with Pydantic schemas (output_type).
- **Guardrails & Resilience:** Uses UsageLimits to cap requests, tool calls, and tokens, plus FallbackModel to handle transient model 503 spikes.

## Project Layout
- 	ask1_tool_agent.py — Tool-calling savings agent with structured output, UsageLimits, and FallbackModel.
- 	est_setup.py — Basic environment and model connectivity check.
- 
otes/ — Local documents for grounded retrieval (Task 2).
- evals/ — Evaluation datasets and test runner (Task 3).

## Quick Start
`powershell
uv sync
# Add GEMINI_API_KEY (or GOOGLE_API_KEY) to a local .env file
uv run python task1_tool_agent.py
