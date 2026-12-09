
import os
import json
import time
import streamlit as st
import chromadb

from google import genai
from google.genai import types


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

st.set_page_config(
    page_title="Image Bakery AI Investigator",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Image Bakery AI Investigator")
st.caption("AI-assisted investigation of Image Bakery build failures")


# --------------------------------------------------
# 2. GEMINI CLIENT
# --------------------------------------------------

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error(
        "GEMINI_API_KEY is not set. "
        "Set it in Command Prompt before starting Streamlit."
    )
    st.stop()

client = genai.Client(api_key=api_key)


# --------------------------------------------------
# 3. SIMULATED IMAGE BAKERY DATA
# --------------------------------------------------

BUILD_LOGS = {
    "12345": """
    Step 1: Pulling Ubuntu 24 base image
    Step 2: Installing Python packages
    Step 3: Running security scan
    ERROR: 403 Forbidden while accessing package repository
    Build failed with exit code 100
    """,

    "12346": """
    Step 1: Pulling Ubuntu 24 base image
    Step 2: Running Docker build
    ERROR: No space left on device
    Build failed with exit code 1
    """,

    "12347": """
    Step 1: Pulling Ubuntu 24 base image
    Step 2: Installing system packages
    ERROR: Could not resolve host: archive.ubuntu.com
    Build failed with exit code 100
    """
}

BUILD_METADATA = {
    "12345": {
        "image": "ubuntu24-python",
        "version": "1.4.0",
        "environment": "DEV",
        "pipeline": "image-bakery-ubuntu24"
    },
    "12346": {
        "image": "ubuntu24-python",
        "version": "1.4.0",
        "environment": "DEV",
        "pipeline": "image-bakery-ubuntu24"
    },
    "12347": {
        "image": "ubuntu24-python",
        "version": "1.4.0",
        "environment": "DEV",
        "pipeline": "image-bakery-ubuntu24"
    }
}


# --------------------------------------------------
# 4. CHROMADB - HISTORICAL FAILURE KNOWLEDGE
# --------------------------------------------------

historical_failures = [
    {
        "id": "HIST-001",
        "failure": "403 Forbidden while downloading Python packages",
        "category": "Repository access",
        "resolution": "Check repository permissions, authentication credentials and access policies."
    },
    {
        "id": "HIST-002",
        "failure": "Could not connect to archive.ubuntu.com",
        "category": "Network connectivity",
        "resolution": "Check DNS resolution, network connectivity, firewall and proxy configuration."
    },
    {
        "id": "HIST-003",
        "failure": "No space left on device during Docker build",
        "category": "Storage",
        "resolution": "Check available disk space, Docker storage usage and worker storage quotas."
    }
]

db = chromadb.PersistentClient(path="./day7_chroma_db")

collection = db.get_or_create_collection(
    name="day7_historical_failures"
)


def create_embedding(text, task_type):
    """Convert text into an embedding vector using Gemini."""

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[text],
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return list(response.embeddings[0].values)


def initialize_knowledge_base():
    """Store historical incidents if the collection is empty."""

    if collection.count() == 0:

        documents = [
            item["failure"] + ". Resolution: " + item["resolution"]
            for item in historical_failures
        ]

        embeddings = [
            create_embedding(
                document,
                "RETRIEVAL_DOCUMENT"
            )
            for document in documents
        ]

        collection.add(
            ids=[item["id"] for item in historical_failures],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {
                    "category": item["category"],
                    "resolution": item["resolution"]
                }
                for item in historical_failures
            ]
        )


# --------------------------------------------------
# 5. AGENT TOOLS
# --------------------------------------------------

def get_build_log(build_id: str) -> str:
    """Retrieve the log for a given Image Bakery build."""

    return BUILD_LOGS.get(
        build_id,
        f"No build log found for build ID {build_id}"
    )


def get_build_metadata(build_id: str) -> str:
    """Retrieve metadata for a given Image Bakery build."""

    metadata = BUILD_METADATA.get(build_id)

    if metadata is None:
        return f"No metadata found for build ID {build_id}"

    return json.dumps(metadata)


def search_historical_failures(query: str) -> str:
    """Find historical failures similar to the current error."""

    query_embedding = create_embedding(
        query,
        "RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2,
        include=["documents", "metadatas", "distances"]
    )

    matches = []

    for i, document in enumerate(results["documents"][0]):
        matches.append({
            "historical_failure": document,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return json.dumps(matches)


# Only these tools are allowed to execute.
AVAILABLE_TOOLS = {
    "get_build_log": get_build_log,
    "get_build_metadata": get_build_metadata,
    "search_historical_failures": search_historical_failures
}


# --------------------------------------------------
# 6. AGENT LOOP
# --------------------------------------------------

def run_agent(build_id):

    history = []
    executed_tools = []

    instructions = f"""
You are an Image Bakery Build Investigation Agent.

Investigate build ID: {build_id}

Your available tools are:
1. get_build_log(build_id)
2. get_build_metadata(build_id)
3. search_historical_failures(query)

Rules:
- First retrieve the build log.
- Then retrieve build metadata.
- If a build log contains an error, search historical failures.
- Use only information returned by the tools.
- Clearly distinguish observed facts from hypotheses.
- Do not claim an exact root cause unless the evidence proves it.
- Do not recommend destructive commands.
- Do not invent build information.
- Once investigation is complete, return a final report.

For every decision, return valid JSON with these fields:

{{
    "action": "tool name or finish",
    "arguments": {{}},
    "reason": "Why you chose this action",
    "final_answer": "Final report, only when action is finish"
}}

If you have completed the investigation, use action "finish".
"""

    for step in range(6):

        prompt = f"""
{instructions}

Tools already executed:
{json.dumps(executed_tools)}

Investigation history:
{json.dumps(history)}

Choose the next action.
Return JSON only.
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
        reason = decision.get("reason", "")

        if action == "finish":
            return {
                "report": decision.get(
                    "final_answer",
                    "The agent did not provide a final report."
                ),
                "history": history,
                "executed_tools": executed_tools
            }

        if action not in AVAILABLE_TOOLS:
            raise ValueError(
                f"Agent requested an unavailable tool: {action}"
            )

        # Validate tool arguments before execution.
        if action in ("get_build_log", "get_build_metadata"):
            if arguments.get("build_id") != build_id:
                raise ValueError("Invalid build ID requested by agent.")

        if action == "search_historical_failures":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("Invalid historical search query.")

        tool_result = AVAILABLE_TOOLS[action](**arguments)

        executed_tools.append({
            "tool": action,
            "reason": reason,
            "arguments": arguments
        })

        history.append({
            "tool": action,
            "result": tool_result
        })

    raise RuntimeError(
        "Agent reached the maximum number of steps without finishing."
    )


# --------------------------------------------------
# 7. STREAMLIT USER INTERFACE
# --------------------------------------------------

build_id = st.text_input(
    "Enter Image Bakery Build ID",
    value="12345"
)

if st.button("Investigate Build", type="primary"):

    if not build_id.strip():
        st.warning("Please enter a build ID.")

    else:
        try:
            with st.spinner("Agent is investigating the build..."):

                initialize_knowledge_base()
                result = run_agent(build_id.strip())

            st.success("Investigation completed!")

            st.subheader("Investigation Report")
            st.markdown(result["report"])

            st.subheader("Agent Execution Trace")

            for index, item in enumerate(
                result["executed_tools"], start=1
            ):
                with st.expander(
                    f"Step {index}: {item['tool']}"
                ):
                    st.write("Reason:", item["reason"])
                    st.write("Arguments:", item["arguments"])

            st.subheader("Retrieved Information")

            for item in result["history"]:
                st.markdown(f"**{item['tool']}**")
                st.code(item["result"], language="text")

        except Exception as error:
            st.error(f"Investigation failed: {error}")

            error_message = str(error)

            if "503" in error_message or "UNAVAILABLE" in error_message:
                st.warning("Gemini service is temporarily unavailable.")

            elif "DLL load failed" in error_message or "pandas" in error_message:
                st.warning(
                    "A local Python dependency or Windows Application "
                    "Control issue occurred. Check the Python environment."
                )

            else:
                st.warning(
                    "An application error occurred. Check the error details."
                )
