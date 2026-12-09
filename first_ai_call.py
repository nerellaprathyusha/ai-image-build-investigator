
from google import genai
import os

# Create an AI client using your API key
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

# Sample Image Bakery build log
build_log = """
Step 1: Pulling Ubuntu base image
Step 2: Running apt-get update
Step 3: Installing Python packages

ERROR: Could not connect to archive.ubuntu.com
Build failed with exit code 100
"""

# Give instructions to the AI
prompt = f"""
You are a DevOps engineer specialising in Docker builds.

Analyse the following build log.

Explain:
1. Which step failed?
2. What error occurred?
3. What is the likely cause?
4. What should an engineer investigate?

Only make claims supported by the log.
If the cause is uncertain, clearly mention that.

Build log:
{build_log}
"""

# Send the prompt to Gemini
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

# Display the response
print("\nAI BUILD FAILURE ANALYSIS")
print("-------------------------")
print(response.text)
