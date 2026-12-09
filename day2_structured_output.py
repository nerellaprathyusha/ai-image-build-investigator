
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Literal
import os


# 1. Define the expected AI response structure
class BuildFailureAnalysis(BaseModel):

    error_category: str = Field(
        description="Category of the build failure"
    )

    failed_step: str = Field(
        description="Pipeline step where the failure occurred"
    )

    root_cause: str = Field(
        description="Likely reason for the failure"
    )

    evidence: list[str] = Field(
        description="Evidence found in the build log"
    )

    recommended_actions: list[str] = Field(
        description="Actions an engineer should investigate"
    )

    confidence: Literal["high", "medium", "low"]

    severity: Literal["critical", "high", "medium", "low"]


# 2. Create Gemini client
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)


# 3. Sample Image Bakery build log
build_log = """
Step 1: Pulling Ubuntu base image
Step 2: Running apt-get update
Step 3: Installing Python packages

ERROR: Could not install python. Failed to connect. 403 forbidden
Build failed with exit code 100
"""


# 4. Prepare the prompt
prompt = f"""
You are a DevOps engineer specialising in Docker builds.

Analyse the following build log.

Identify the likely root cause.
Use only the available evidence.
Do not invent missing information.
distinguish confirmed facts from assumptions.

If the exact failed step cannot be confirmed,
clearly mention that in your response.

Build log:
{build_log}
"""


# 5. Send request with structured output configuration
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=BuildFailureAnalysis
    )
)


# 6. Read the structured response
result = response.parsed

print("\nAI BUILD FAILURE ANALYSIS")
print("-------------------------")

if result is not None:
    print(result.model_dump_json(indent=2))
else:
    print("No structured response received.")
    print(response.text)
