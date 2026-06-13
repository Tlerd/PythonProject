import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
)

vector = embeddings.embed_query("today is a good day")

print(f"Embedding dimensions: {len(vector)}")
print(vector[:5])
