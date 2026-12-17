import json
import sys
import time
from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_ai import UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded

# ==============================================================================
# STEP 1: RESOLVE PROJECT PATHS & IMPORT TASK 2 + SQLITE LOGGER
# ==============================================================================
# Ensure the repository root (agent-lab/) is importable regardless of where
# PowerShell invokes this script from.
REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_CASES_PATH = Path(__file__).resolve().parent / "eval_cases.jsonl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from db import log_run  # noqa: E402
from task2_grounded_agent import agent  # noqa: E402


# ==============================================================================
# STEP 2: DEFINE EVALUATION CASE & SCORING SCHEMAS
# ==============================================================================
class EvalCase(BaseModel):
    id: str
    prompt: str
    expected_grounded: bool
    expected_sources: list[str] = Field(default_factory=list)
    max_latency_ms: int = 25000


class EvalResult(BaseModel):
    case_id: str
    passed: bool
    reasons: list[str]
    actual_grounded: bool
    expected_grounded: bool
    actual_sources: list[str]
    expected_sources: list[str]
    latency_ms: int
    requests: int
    tool_calls: int
    total_tokens: int


# ==============================================================================
# STEP 3: LOAD TEST CASES FROM JSONL
# ==============================================================================
def load_eval_cases(path: Path = EVAL_CASES_PATH) -> list[EvalCase]:
    """Read non-empty JSON lines from eval_cases.jsonl into validated EvalCase objects."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    cases: list[EvalCase] = []
    # utf-8-sig automatically strips a Windows UTF-8 BOM if present
    for line_num, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.lstrip("\ufeff").strip()
        if not line:
            continue
        data = json.loads(line)
        cases.append(EvalCase.model_validate(data))
    return cases


# ==============================================================================
# STEP 4: SCORE ONE AGENT EXECUTION AGAINST EXPECTATIONS & GUARDRAILS
# ==============================================================================
def evaluate_single_case(case: EvalCase) -> EvalResult:
    """Run one eval case with strict UsageLimits, check assertions, and log to SQLite."""
    limits = UsageLimits(
        request_limit=5,
        tool_calls_limit=3,
        total_tokens_limit=8000,
    )

    start_time = time.perf_counter()
    reasons: list[str] = []

    try:
        result = agent.run_sync(case.prompt, usage_limits=limits)
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        usage = result.usage
        output = result.output

        # Check 1: Did grounding / abstention match expectation?
        if output.is_grounded != case.expected_grounded:
            reasons.append(
                f"is_grounded={output.is_grounded}, expected {case.expected_grounded}"
            )

        # Check 2: Did the cited sources include all expected filenames?
        missing_sources = [s for s in case.expected_sources if s not in output.sources]
        if missing_sources:
            reasons.append(f"missing expected sources: {missing_sources} (got {output.sources})")

        # If abstaining (expected_grounded=False), sources should ideally stay empty
        if not case.expected_grounded and output.sources:
            reasons.append(f"expected empty sources on abstention, got {output.sources}")

        # Check 3: Did latency stay within the case threshold?
        if latency_ms > case.max_latency_ms:
            reasons.append(f"latency {latency_ms} ms exceeded {case.max_latency_ms} ms")

        # Check 4: Did the agent actually use its retrieval tool?
        if usage.tool_calls < 1:
            reasons.append("expected at least 1 tool call to search_local_notes")

        passed = len(reasons) == 0

        # Record eval execution in SQLite so you can track trends across runs
        log_run(
            task_name="task3_eval_harness",
            prompt=f"[{case.id}] {case.prompt}",
            answer=output.answer,
            is_grounded=output.is_grounded,
            sources=output.sources,
            latency_ms=latency_ms,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            total_tokens=usage.total_tokens,
        )

        return EvalResult(
            case_id=case.id,
            passed=passed,
            reasons=reasons,
            actual_grounded=output.is_grounded,
            expected_grounded=case.expected_grounded,
            actual_sources=output.sources,
            expected_sources=case.expected_sources,
            latency_ms=latency_ms,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            total_tokens=usage.total_tokens,
        )

    except UsageLimitExceeded as exc:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return EvalResult(
            case_id=case.id,
            passed=False,
            reasons=[f"UsageLimitExceeded: {exc}"],
            actual_grounded=False,
            expected_grounded=case.expected_grounded,
            actual_sources=[],
            expected_sources=case.expected_sources,
            latency_ms=latency_ms,
            requests=0,
            tool_calls=0,
            total_tokens=0,
        )
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return EvalResult(
            case_id=case.id,
            passed=False,
            reasons=[f"{type(exc).__name__}: {exc}"],
            actual_grounded=False,
            expected_grounded=case.expected_grounded,
            actual_sources=[],
            expected_sources=case.expected_sources,
            latency_ms=latency_ms,
            requests=0,
            tool_calls=0,
            total_tokens=0,
        )


# ==============================================================================
# STEP 5: RUN FULL SUITE & PRINT SUMMARY REPORT
# ==============================================================================
def main() -> None:
    cases = load_eval_cases()
    results: list[EvalResult] = []

    print(f"Running {len(cases)} evaluation cases from {EVAL_CASES_PATH.name}...\n", flush=True)

    for case in cases:
        print(f"-> Evaluating [{case.id}]...", flush=True)
        res = evaluate_single_case(case)
        results.append(res)
        status = "PASS" if res.passed else "FAIL"
        detail = f" | reasons={res.reasons}" if res.reasons else ""
        print(
            f"   [{status}] {res.case_id} | grounded={res.actual_grounded} "
            f"(exp={res.expected_grounded}) | sources={res.actual_sources} | "
            f"{res.latency_ms} ms | req={res.requests} tools={res.tool_calls} "
            f"tokens={res.total_tokens}{detail}",
            flush=True,
        )

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    avg_latency = (
        int(sum(r.latency_ms for r in results) / total_count) if total_count else 0
    )
    total_tokens = sum(r.total_tokens for r in results)

    print("\n=== EVAL SUMMARY ===")
    print(f"Passed:       {passed_count}/{total_count}")
    print(f"Avg Latency:  {avg_latency} ms")
    print(f"Total Tokens: {total_tokens}")

    # Exit with non-zero status if any test failed (useful for CI/CD later)
    if passed_count < total_count:
        sys.exit(1)


if __name__ == "__main__":
    main()