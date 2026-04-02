import chromadb
from chromadb import PersistentClient
from google import genai
from google.genai import types
from google.adk.tools import FunctionTool

import json
import os
import yaml

CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "chromadb_config.yaml"
)

# Loading the chromadb_config file
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# Loading the environment variables
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = config["env"]["google_genai_use_vertexai"]
os.environ["GOOGLE_CLOUD_PROJECT"] = config["env"]["project"]
os.environ["GOOGLE_CLOUD_LOCATION"] = config["env"]["location"]

# Creating genai client for validation
client_genai = genai.Client(
    vertexai=config["genai"]["vertexai"],
    project=config["env"]["project"],
    location=config["env"]["location"]
)

# Initialzing ChromaDB — resolve persist_path relative to this file, not cwd
_raw_persist_path = config["chromadb"]["persist_path"]
_persist_path = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), _raw_persist_path)
    if not os.path.isabs(_raw_persist_path)
    else _raw_persist_path
)
chroma_client = PersistentClient(path=_persist_path)

# Embedding model and parameters
MODEL_ID = config["embedding"]["model_id"]
TASK_TYPE = config["embedding"]["task_type"]
OUTPUT_DIM = config["embedding"]["output_dimensionality"]

DEFAULT_TOP_K = config["retrieval"]["top_k"]

# Function to query ChromaDB
def query_chromadb(ticket_text: str, top_k: int = None) -> str:
    """
    Queries the ChromaDB collection with the given ticket text.
    """

    if not ticket_text or ticket_text.strip() == "":
        return json.dumps({"error": "Empty ticket_text received"})

    if top_k is None:
        top_k = DEFAULT_TOP_K

    query_embedding = client_genai.models.embed_content(
        model=MODEL_ID,
        contents=[ticket_text],
        config=types.EmbedContentConfig(
            task_type=TASK_TYPE,
            output_dimensionality=OUTPUT_DIM
        )
    ).embeddings[0].values

    collection = chroma_client.get_collection(
        name=config["chromadb"]["collection_name"]
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = [
        {"document": doc, "metadata": meta}
        for doc, meta in zip(
            results.get("documents", [[]])[0],
            results.get("metadatas", [[]])[0]
        )
    ]

    if not docs:
        return json.dumps({"error": "No results found"})

    return json.dumps(docs)


# Wrapping the function in ADK Format
chromadb_tool = FunctionTool(func=query_chromadb)

