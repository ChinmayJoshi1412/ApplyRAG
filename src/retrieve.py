import chromadb
from sentence_transformers import SentenceTransformer
from init_chroma import collection
from init_embedder import init_embedding_model

embedder = init_embedding_model()

def retrieve(question: str, k: int = 5):
    q_emb = embedder.encode([question], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]