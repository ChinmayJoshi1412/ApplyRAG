import chromadb
import os
from dotenv import load_dotenv
from collections import Counter


load_dotenv()  # Load environment variables from .env file

persist_directory = os.getenv("PERSIST_DIRECTORY")  # Get the directory path from an environment variable

client = chromadb.PersistentClient(path=persist_directory)  # Get the directory path from an environment variable)

collection = client.get_or_create_collection(name="college_docs", metadata={"hnsw:space": "cosine"})

# print("Total chunks:", collection.count())

def chunks_per_source():
    result = collection.get(include=["metadatas"])

    counts = Counter(
        metadata["source"]
        for metadata in result["metadatas"]
        if metadata and "source" in metadata
    )

    return dict(counts)

print(chunks_per_source())