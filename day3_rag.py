
from google import genai
from google.genai import types
import chromadb
import os


# --------------------------------------------------
# 1. Create Gemini client
# --------------------------------------------------

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 2. Historical Image Bakery failures
# --------------------------------------------------

historical_failures = [
    {
        "id": "failure-001",
        "text": """
        Failure: Could not connect to archive.ubuntu.com
        Category: Network connectivity
        Resolution: Check DNS resolution, proxy configuration,
        firewall rules and network connectivity.
        """,
        "category": "network"
    },
    {
        "id": "failure-002",
        "text": """
        Failure: Unable to locate package python3.12
        Category: Package repository configuration
        Resolution: Verify that the required Ubuntu repository
        is enabled and that apt package indexes are updated.
        """,
        "category": "package"
    },
    {
        "id": "failure-003",
        "text": """
        Failure: 403 Forbidden while downloading Python packages
        Category: Repository access
        Resolution: Check repository permissions, authentication
        credentials and access policies.
        """,
        "category": "authentication"
    },
    {
        "id": "failure-004",
        "text": """
        Failure: No space left on device during Docker build
        Category: Storage
        Resolution: Check available disk space, Docker storage
        usage and temporary build files.
        """,
        "category": "storage"
    }
]


# --------------------------------------------------
# 3. Function to generate embeddings
# --------------------------------------------------

def generate_embedding(text, task_type):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return response.embeddings[0].values


# --------------------------------------------------
# 4. Create a local ChromaDB database
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path="./image_bakery_db"
)

collection = chroma_client.get_or_create_collection(
    name="build_failures",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 5. Convert historical failures into embeddings
# --------------------------------------------------

for failure in historical_failures:

    embedding = generate_embedding(
        failure["text"],
        "RETRIEVAL_DOCUMENT"
    )

    collection.upsert(
        ids=[failure["id"]],
        embeddings=[embedding],
        documents=[failure["text"]],
        metadatas=[
            {"category": failure["category"]}
        ]
    )

print("Historical failures stored successfully.")


# --------------------------------------------------
# 6. New build failure to investigate
# --------------------------------------------------

new_build_log = """
Step 1: Pulling Ubuntu base image
Step 2: Running Docker build
ERROR: No space left on device
Build failed with exit code 1
"""


# --------------------------------------------------
# 7. Search for similar historical failures
# --------------------------------------------------

query_embedding = generate_embedding(
    new_build_log,
    "RETRIEVAL_QUERY"
)

search_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

print("\nSIMILAR HISTORICAL FAILURES")
print("--------------------------")

retrieved_history = []

for document in search_results["documents"][0]:
    print(document)
    retrieved_history.append(document)


# --------------------------------------------------
# 8. Give the retrieved history to Gemini
# --------------------------------------------------

history_context = "\n\n".join(retrieved_history)

prompt = f"""
You are an Image Bakery build failure investigator.

Analyse the new build log using the historical incidents
provided below as supporting reference information.

New build log:
{new_build_log}

Relevant historical incidents:
{history_context}

Instructions:
1. Analyse the new build log.
2. Use historical incidents as reference, not as proof.
3. Clearly distinguish observed facts from hypotheses.
4. Do not invent log messages.
5. Recommend investigation steps.
6. If the historical incidents do not explain the failure,
   clearly say so.
"""

response = client.models.generate_content(
    model=GENERATION_MODEL,
    contents=prompt
)

print("\nAI BUILD FAILURE INVESTIGATION")
print("------------------------------")
print(response.text)
