from sentence_transformers import SentenceTransformer

def init_embedding_model(model_name="BAAI/bge-small-en-v1.5"):
    """
    Initialize the embedding model.

    Args:
        model_name (str): Name of the embedding model to use.

    Returns:
        SentenceTransformer: Initialized embedding model.
    """
    return SentenceTransformer(model_name)
