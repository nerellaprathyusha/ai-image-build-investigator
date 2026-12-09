from google import genai
from google.genai import types

import os
import json

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"

BUILD_LOGS = {
    "12345": """
    Step 1: Pulling Ubuntu 24 base image
    Step 2: Installing Python packages
    ERROR: 403 Forbidden while accessing package repository
    Build failed with exit code 100
    """
}

BUILD_METADATA = {
    "12345": {
        "image": "ubuntu24-python",
        "version": "1.4.0",
        "environment": "DEV",
        "pipeline": "image-bakery-ubuntu24"
    }
}

HISTORICAL_FAILURES = [
    {
        "error": "403 Forbidden while downloading Python packages",
        "category": "Repository access",
        "resolution": "Check repository permissions, authentication credentials and access policies."
    },
    {
        "error": "Could not connect to archive.ubuntu.com",
        "category": "Network connectivity",
        "resolution": "Check DNS resolution, proxy configuration and network connectivity."
    },
    {
        "error": "No space left on device",
        "category": "Storage",
        "resolution": "Check available disk space and build worker storage capacity."
    }
]

def get_build_log(build_id):
    print(f"\n[TOOL EXECUTED] get_build_log({build_id})")

    return BUILD_LOGS.get(
        build_id,
        "No build log found for this ID."
    )


def get_build_metadata(build_id):
    print(f"\n[TOOL EXECUTED] get_build_metadata({build_id})")

    return BUILD_METADATA.get(
        build_id,
        "No metadata found for this ID."
    )


def search_historical_failures(query):
    print(f"\n[TOOL EXECUTED] search_historical_failures({query})")

    query_words = query.lower().split()

    matches = []

    for incident in HISTORICAL_FAILURES:
        incident_text = (
            incident["error"] + " " +
            incident["category"] + " " +
            incident["resolution"]
        ).lower()

        if any(word in incident_text for word in query_words):
            matches.append(incident)

    return matches

def get_build_log(build_id):
    print(f"\n[TOOL EXECUTED] get_build_log({build_id})")

    return BUILD_LOGS.get(
        build_id,
        "No build log found for this ID."
    )


def get_build_metadata(build_id):
    print(f"\n[TOOL EXECUTED] get_build_metadata({build_id})")

    return BUILD_METADATA.get(
        build_id,
        "No metadata found for this ID."
    )


def search_historical_failures(query):
    print(f"\n[TOOL EXECUTED] search_historical_failures({query})")

    query_words = query.lower().split()

    matches = []

    for incident in HISTORICAL_FAILURES:
        incident_text = (
            incident["error"] + " " +
            incident["category"] + " " +
            incident["resolution"]
        ).lower()

        if any(word in incident_text for word in query_words):
            matches.append(incident)

    return matches

AVAILABLE_TOOLS = {
    "get_build_log": get_build_log,
    "get_build_metadata": get_build_metadata,
    "search_historical_failures": search_historical_failures
}

AGENT_INSTRUCTIONS = """
You are an Image Bakery Build Investigation Agent.

Your goal is to investigate a build using the available tools.

Follow these rules:

1. Retrieve the build log first.
2. Retrieve the build metadata.
3. If the log contains an error, search historical failures
   for similar incidents.
4. Examine the results before deciding what to do next.
5. Once you have enough information, produce a final report.

You can choose only from these actions:

- get_build_log
- get_build_metadata
- search_historical_failures
- finish

Return ONLY valid JSON in this format:

{
    "action": "tool_name",
    "arguments": {},
    "reason": "Why you chose this action",
    "final_answer": ""
}

For the finish action, put your investigation report
in final_answer.

Never invent build information.
Clearly distinguish observed facts from hypotheses.
Do not recommend executing destructive actions.
"""

def run_agent(build_id):

    history = []

    for step in range(6):

        print(f"\n========== AGENT STEP {step + 1} ==========")

        prompt = f"""
        {AGENT_INSTRUCTIONS}

        Build ID: {build_id}

        Information collected so far:
        {json.dumps(history, indent=2)}

        Decide the next action.
        """

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        decision = json.loads(response.text)

        action = decision.get("action")
        arguments = decision.get("arguments", {})

        print("Agent decision:", action)
        print("Reason:", decision.get("reason"))

        # Check whether the agent wants to finish
        if action == "finish":
            print("\nFINAL INVESTIGATION REPORT")
            print("--------------------------")
            print(decision.get("final_answer"))
            return

        # Validate the requested tool
        if action not in AVAILABLE_TOOLS:
            print("Rejected: Agent requested an unavailable tool.")
            return

        # Execute the approved tool
        tool_function = AVAILABLE_TOOLS[action]

        result = tool_function(**arguments)

        # Save the tool result for the next agent step
        history.append({
            "step": step + 1,
            "tool": action,
            "arguments": arguments,
            "result": result
        })

    print("\nMaximum agent steps reached.")
    print("The agent stopped to prevent an endless loop.")

if __name__ == "__main__":

    print("IMAGE BAKERY AGENT")
    print("==================")

    run_agent("12345")   