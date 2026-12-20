from sentence_transformers import SentenceTransformer

def init_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Initialize the embedding model.

    Args:
        model_name (str): Name of the embedding model to use.

    Returns:
        SentenceTransformer: Initialized embedding model.
    """
    return SentenceTransformer(model_name)
