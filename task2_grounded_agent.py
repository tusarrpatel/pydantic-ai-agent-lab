import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.settings import ModelSettings

# Import our SQLite helper (db.py) to save every run into agent_runs.db
from db import log_run

# ==============================================================================
# STEP 1: LOAD SECRETS & LOCATE THE LOCAL NOTES FOLDER
# ==============================================================================
# Reads your API key from .env so no secret keys are hardcoded in the script.
load_dotenv()
assert os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"), (
    "Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env"
)

# Points to C:\Users\Kritika\agent-lab\notes where your .md / .txt files live
NOTES_DIR = Path(__file__).parent / "notes"


# ==============================================================================
# STEP 2: DEFINE THE OUTPUT CONTRACT (ANTI-HALLUCINATION FORM)
# ==============================================================================
# Purpose: Force the AI to separate proven facts from missing information.
# Instead of guessing when a fact isn't in your notes, the AI must set
# is_grounded=False and leave sources empty.
class GroundedAnswer(BaseModel):
    answer: str = Field(
        description="Direct answer based ONLY on retrieved notes, or a clear refusal if not found."
    )
    is_grounded: bool = Field(
        description="True ONLY if the local notes explicitly contain the answer; False otherwise."
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Exact filenames from notes/ that support the answer (empty if not grounded).",
    )


# ==============================================================================
# STEP 3: CHOOSE THE AI MODEL (WITH AUTOMATIC BACKUP)
# ==============================================================================
# Purpose: If the main model hits a temporary 503 overload, FallbackModel
# automatically switches to the backup model without crashing your script.
model = FallbackModel(
    "google:gemini-3.8-flash",
    "google:gemini-3.5-flash-lite",
)


# ==============================================================================
# STEP 4: CREATE THE AGENT, TIMEOUT GUARDRAIL & STRICT GROUNDING RULES
# ==============================================================================
# Purpose: Connect the model, the GroundedAnswer form, a 25-second per-request
# timeout (so hung connections fail fast), and strict rules telling the AI to
# ALWAYS search local files first and NEVER rely on outside memory.
agent = Agent(
    model,
    output_type=GroundedAnswer,
    model_settings=ModelSettings(request_timeout=25.0),
    instructions=(
        "You answer questions strictly using local files retrieved via search_local_notes. "
        "Always call search_local_notes first. "
        "Never use outside knowledge or guess. If the notes do not contain the answer, "
        "set is_grounded=False, leave sources empty, and clearly say the notes do not cover it."
    ),
)


# ==============================================================================
# STEP 5: REGISTER THE LOCAL SEARCH TOOL (ZERO-COST KEYWORD RETRIEVAL)
# ==============================================================================
# Purpose: Instead of sending every file to the AI (slow & costly), Python
# searches notes/ locally and returns only the top matching lines + filenames.
# Note: The AI reads the docstring below to understand how to call this tool.
@agent.tool_plain
def search_local_notes(query: str, max_results: int = 5) -> list[dict[str, str | int]]:
    """Search local Markdown and text files in notes/ for lines matching query keywords."""
    if not NOTES_DIR.exists():
        return []

    # Break the search query into lowercase words and skip common filler words
    stop_words = {"the", "is", "are", "for", "and", "how", "what", "when", "can", "to", "in", "of"}
    keywords = [
        word for word in re.findall(r"[a-z0-9]+", query.lower())
        if len(word) >= 2 and word not in stop_words
    ]
    if not keywords:
        return []

    matches: list[dict[str, str | int]] = []

    # Loop through every .md and .txt file inside notes/
    for file_path in sorted(NOTES_DIR.glob("*")):
        if file_path.suffix.lower() not in {".md", ".txt"} or not file_path.is_file():
            continue

        lines = file_path.read_text(encoding="utf-8").splitlines()
        for line_num, line in enumerate(lines, start=1):
            clean_line = line.strip()
            if not clean_line:
                continue

            # Count how many query keywords appear in this line
            lower_line = clean_line.lower()
            score = sum(1 for kw in keywords if kw in lower_line)

            # Save any line that matched at least one keyword, along with its filename
            if score > 0:
                matches.append(
                    {
                        "source": file_path.name,
                        "line": line_num,
                        "score": score,
                        "snippet": clean_line,
                    }
                )

    # Rank best-matching lines at the top and return only the top max_results
    matches.sort(key=lambda item: int(item["score"]), reverse=True)
    return matches[:max_results]


# ==============================================================================
# STEP 6: RUN ONE QUESTION, ENFORCE GUARDRAILS, AND LOG TO SQLITE
# ==============================================================================
def ask_notes(question: str) -> None:
    """Run one grounded question, enforce limits, print result, and log to SQLite."""
    # Circuit breaker: prevents infinite tool loops and caps token spend per question
    limits = UsageLimits(
        request_limit=5,          # Max 5 round-trips to the AI model
        tool_calls_limit=3,       # Max 3 searches in notes/
        total_tokens_limit=8000,  # Hard cap on tokens per run
    )

    # Print progress immediately so you know the script is running (not frozen)
    print(f"\nAsking: {question}", flush=True)
    start_time = time.perf_counter()

    try:
        # Run the full loop:
        # 1. AI reads question -> calls search_local_notes(...)
        # 2. Python searches notes/ -> hands back matching snippets + filenames
        # 3. AI fills out GroundedAnswer (answer, is_grounded, sources)
        result = agent.run_sync(question, usage_limits=limits)
        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # In Pydantic AI v2, result.usage is a property (not a method)
        usage = result.usage
        output = result.output

        # Record this run in SQLite (agent_runs.db) so you have an audit trail
        row_id = log_run(
            task_name="task2_grounded_agent",
            prompt=question,
            answer=output.answer,
            is_grounded=output.is_grounded,
            sources=output.sources,
            latency_ms=latency_ms,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            total_tokens=usage.total_tokens,
        )

        # Print the structured answer and the SQLite log summary
        print(f"Q: {question}")
        print(output.model_dump_json(indent=2))
        print(
            f"[Logged to SQLite row #{row_id} | {latency_ms} ms | "
            f"requests={usage.requests} | tool_calls={usage.tool_calls} | tokens={usage.total_tokens}]"
        )

    except UsageLimitExceeded as exc:
        # Clean exit if the agent ever exceeds the UsageLimits above
        print(f"Stopped safely by usage limit: {exc}")
    except Exception as exc:
        # Cleanly report timeouts or transient API errors without crashing the next test
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        print(f"Failed after {elapsed_ms} ms: {type(exc).__name__}: {exc}")


# ==============================================================================
# STEP 7: TEST BOTH CASES (FOUND IN NOTES vs. MISSING FROM NOTES)
# ==============================================================================
def main() -> None:
    # Case 1: Answer exists in notes/company_policy.md
    # Expected: is_grounded=True, sources=["company_policy.md"]
    ask_notes("What is the monthly home office internet stipend and remote work limit?")

    # Case 2: Answer does NOT exist anywhere in notes/
    # Expected: is_grounded=False, sources=[], polite refusal without guessing
    ask_notes("What is the company dental insurance reimbursement limit?")


if __name__ == "__main__":
    main()