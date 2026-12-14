import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models.fallback import FallbackModel

# 1. LOAD SECRETS
# Reads GEMINI_API_KEY / GOOGLE_API_KEY from your local .env file
# so you never hardcode secret keys inside your Python script.
load_dotenv()
assert os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"), (
    "Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env"
)


# 2. DEFINE THE OUTPUT CONTRACT (PYDANTIC SCHEMA)
# Instead of returning messy free-form text, the AI MUST fill out these exact fields.
# Pydantic AI automatically checks the types (float, int, str) and asks the AI
# to fix itself if a field is missing or has the wrong type.
class SavingsPlanResult(BaseModel):
    goal_name: str = Field(description="Short label for the savings goal")
    monthly_deposit_eur: float = Field(description="Required monthly deposit in EUR")
    months_needed: int = Field(description="Number of months to reach the target")
    projected_total_eur: float = Field(description="Projected total after all months")
    summary: str = Field(description="Concise 1-2 sentence explanation")


# 3. CHOOSE THE AI MODEL (WITH BACKUP)
# FallbackModel tries the first model; if it fails (e.g., temporary 503 overload),
# it automatically switches to the second model without crashing your script.
model = FallbackModel(
    "google:gemini-3.8-flash",
    "google:gemini-3.5-flash-lite",
)

# 4. CREATE THE AGENT
# Connects the AI model, the required output form (SavingsPlanResult),
# and short rules telling the AI to use our tool rather than guessing math.
agent = Agent(
    model,
    output_type=SavingsPlanResult,
    instructions=(
        "You are a concise financial calculation assistant. "
        "Always call calculate_monthly_savings for savings math; never estimate math in your head."
    ),
)


# 5. REGISTER A PYTHON TOOL FOR EXACT WORK
# @agent.tool_plain exposes this Python function to the AI.
# Important: The AI reads the function name, type hints (float, int), and docstring
# below to understand WHEN to call this tool and WHAT inputs to pass.
@agent.tool_plain
def calculate_monthly_savings(
    target_amount: float,
    current_savings: float,
    monthly_deposit: float,
    annual_interest_rate_pct: float = 0.0,
) -> dict[str, float | int]:
    """Deterministically calculate months needed and projected balance for a savings goal."""
    # Guard against invalid input that would cause an infinite loop in Python
    if monthly_deposit <= 0 and current_savings < target_amount:
        raise ValueError("monthly_deposit must be greater than 0 when target is not yet met.")

    balance = max(0.0, current_savings)
    monthly_rate = (annual_interest_rate_pct / 100.0) / 12.0
    months = 0
    max_sim_months = 600  # Safety cap (50 years) so the while loop always finishes

    # Python does the exact math here (AI does NOT do arithmetic)
    while balance < target_amount and months < max_sim_months:
        balance = balance * (1.0 + monthly_rate) + monthly_deposit
        months += 1

    # Return clean numbers back to the AI so it can write the final summary
    return {
        "target_amount": round(target_amount, 2),
        "current_savings": round(current_savings, 2),
        "monthly_deposit": round(monthly_deposit, 2),
        "annual_interest_rate_pct": annual_interest_rate_pct,
        "months_needed": months,
        "projected_total": round(balance, 2),
    }


def main() -> None:
    # Plain-English user question (AI extracts the numbers from this sentence)
    prompt = (
        "I have EUR 1,200 saved toward a EUR 6,000 emergency fund. "
        "I can save EUR 400 per month at 2.0% annual interest. How long will it take?"
    )

    # 6. SET COST & LOOP GUARDRAILS (CIRCUIT BREAKER)
    # Stops the agent automatically if a bug makes it call the model or tools too many times.
    limits = UsageLimits(
        request_limit=5,       # Max 5 round-trips to the AI model
        tool_calls_limit=3,    # Max 3 Python tool executions
        total_tokens_limit=8000,  # Hard cap on total tokens used in this run
    )

    try:
        # 7. RUN THE AGENT LOOP
        # Step A: AI reads prompt -> decides to call calculate_monthly_savings(...)
        # Step B: Python runs calculate_monthly_savings(...) -> returns exact numbers
        # Step C: AI formats the result into SavingsPlanResult -> returns validated object
        result = agent.run_sync(prompt, usage_limits=limits)

        print("=== Structured Output (SavingsPlanResult) ===")
        print(result.output.model_dump_json(indent=2))

        # Shows how many requests, tool calls, and tokens this run actually used
        print("\n=== Run Usage ===")
        print(result.usage())

    except UsageLimitExceeded as exc:
        # Clean fallback if the agent hits any of the UsageLimits above
        print(f"Stopped safely by usage limit: {exc}")


if __name__ == "__main__":
    main()