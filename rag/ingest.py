from pypdf import PdfReader
from qdrant_client import QdrantClient, models
import streamlit as st
import tempfile
import uuid

from config import COLLECTION_NAME, EMBEDDING_MODEL_NAME, VECTOR_SIZE
from rag.embedding import make_document


@st.cache_resource
def get_qdrant_client():
    """
    Connexion à Qdrant Cloud.
    cloud_inference=True permet d'utiliser le modèle d'embedding dans le cloud,
    sans télécharger le modèle localement.
    """
    client = QdrantClient(
        url=st.secrets["QDRANT_URL"],
        api_key=st.secrets["QDRANT_API_KEY"],
        cloud_inference=True
    )
    return client


def create_collection_if_not_exists():
    """
    Crée la collection Qdrant Cloud avec la bonne dimension.
    Si la collection existe déjà avec une mauvaise dimension,
    elle est supprimée puis recréée dans le même cluster.
    """
    client = get_qdrant_client()

    collections = client.get_collections().collections
    collection_names = [collection.name for collection in collections]

    if COLLECTION_NAME in collection_names:
        info = client.get_collection(collection_name=COLLECTION_NAME)

        vectors_config = info.config.params.vectors

        # Cas 1 : configuration simple sous forme dict
        if isinstance(vectors_config, dict):
            if "size" in vectors_config:
                current_size = vectors_config["size"]
            else:
                # Cas vector nommé, exemple: {"": {"size": 1536, ...}}
                first_vector_config = list(vectors_config.values())[0]
                current_size = first_vector_config["size"]

        # Cas 2 : configuration sous forme objet
        else:
            current_size = vectors_config.size

        if current_size != VECTOR_SIZE:
            st.warning(
                f"Collection existante avec dimension {current_size}. "
                f"Recréation avec dimension {VECTOR_SIZE}..."
            )

            client.delete_collection(collection_name=COLLECTION_NAME)

            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE
                )
            )

            st.success(
                f"Collection recréée avec la bonne dimension : {VECTOR_SIZE}"
            )
        else:
            st.success(
                f"Collection déjà correcte avec dimension : {current_size}"
            )

    else:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        st.success(
            f"Collection créée avec dimension : {VECTOR_SIZE}"
        )

def read_pdf(uploaded_file):
    """
    Extraire le texte depuis un fichier PDF importé dans Streamlit.
    """
    text = ""

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    reader = PdfReader(tmp_path)

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def chunk_text(text, chunk_size=700, overlap=150):
    """
    Découper le texte en morceaux appelés chunks.
    chunk_size : taille de chaque morceau
    overlap : chevauchement entre deux morceaux
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def index_chunks(chunks, file_name):
    """
    Envoie les chunks vers Qdrant Cloud.
    Les embeddings sont générés automatiquement par Qdrant Cloud Inference.
    """
    client = get_qdrant_client()

    documents = []
    ids = []
    payloads = []

    for chunk in chunks:
        documents.append(make_document(chunk))
        ids.append(str(uuid.uuid4()))
        payloads.append(
            {
                "text": chunk,
                "source": file_name
            }
        )

    client.upload_collection(
        collection_name=COLLECTION_NAME,
        vectors=documents,
        ids=ids,
        payload=payloads
    )