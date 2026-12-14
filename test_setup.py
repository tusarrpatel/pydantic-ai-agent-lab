import os
from dotenv import load_dotenv
from pydantic_ai import Agent

load_dotenv()
assert os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"), (
    "Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env"
)

agent = Agent("google:gemini-3.8-flash", system_prompt="Reply in 5 words or fewer.")
result = agent.run_sync("Confirm setup works.")
print(result.output)