
from google import genai
from google.genai import types
import os


# --------------------------------------------------
# 1. Create Gemini client
# --------------------------------------------------

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 2. Simulated Image Bakery build data
# --------------------------------------------------

BUILD_LOGS = {
    "12345": """
    Step 1: Pulling Ubuntu 24 base image
    Step 2: Installing Python packages
    Step 3: Running security scan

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


# --------------------------------------------------
# 3. Define our first tool
# --------------------------------------------------

def get_build_log(build_id: str) -> str:
    """
    Retrieve the build log for a given Image Bakery build ID.

    Args:
        build_id: The unique build identifier.
    """

    print(f"\n[TOOL EXECUTED] get_build_log({build_id})")

    log = BUILD_LOGS.get(build_id)

    if log is None:
        return f"No build log found for build ID {build_id}"

    return log


# --------------------------------------------------
# 4. Define our second tool
# --------------------------------------------------

def get_build_metadata(build_id: str) -> str:
    """
    Retrieve image and pipeline metadata for a build.

    Args:
        build_id: The unique build identifier.
    """

    print(f"\n[TOOL EXECUTED] get_build_metadata({build_id})")

    metadata = BUILD_METADATA.get(build_id)

    if metadata is None:
        return f"No metadata found for build ID {build_id}"

    return str(metadata)

    # third tool

def get_image_version(image_name: str) -> str:
    """
    Retrieve the latest available version of an Image Bakery image.

    Args:
        image_name: Name of the image.
    """

    print(f"\n[TOOL EXECUTED] get_image_version({image_name})")

    versions = {
        "ubuntu24-python": "1.4.0",
        "ubi9-python": "2.1.0"
    }

    return versions.get(image_name, "Image not found")


# --------------------------------------------------
# 5. Give the tools to Gemini
# --------------------------------------------------

tools = [
    get_build_log,
    get_build_metadata,
    get_image_version
]


# --------------------------------------------------
# 6. Ask Gemini to investigate a build
# --------------------------------------------------

user_request = """
Investigate Image Bakery build 99999.

First retrieve its build log and metadata using the
available tools.

Then analyse the failure.

Clearly distinguish observed facts from hypotheses.
Recommend appropriate investigation steps.

Do not invent information that is not present
in the retrieved data.

Also get the latest image available version
for the image ubuntu24-python.
"""


print("IMAGE BAKERY AI INVESTIGATOR")
print("---------------------------")


# Create a chat session with the available tools
chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(
        tools=tools
    )
)


# Send the request
try:
    response = chat.send_message(user_request)

    print("\nINVESTIGATION REPORT")
    print("--------------------")
    print(response.text)

except Exception as error:
    print("\nGemini request could not be completed.")
    print("Error:", error)
    print("Please try again after some time.")