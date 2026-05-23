from qdrant_client import models
from config import EMBEDDING_MODEL_NAME


def make_document(text):
    """
    Préparer un texte pour que Qdrant Cloud génère son embedding.
    Le modèle n'est pas chargé localement.
    """
    return models.Document(
        text=text,
        model=EMBEDDING_MODEL_NAME
    )