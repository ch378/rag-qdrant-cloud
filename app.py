import streamlit as st

from rag.ingest import (
    create_collection_if_not_exists,
    read_pdf,
    chunk_text,
    index_chunks
)

from rag.retrieval import search_context
from rag.generation import generate_answer


# ==============================
# Page config
# ==============================

st.set_page_config(
    page_title="TP2 RAG - Qdrant Cloud",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================
# CSS Design Professionnel
# ==============================

st.markdown(
    """
    <style>
        /* Background général */
        .stApp {
            background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
            color: #111827;
        }

        /* Header */
        .main-header {
            background: linear-gradient(135deg, #111827 0%, #1e3a8a 50%, #4f46e5 100%);
            padding: 35px 40px;
            border-radius: 24px;
            color: white;
            margin-bottom: 30px;
            box-shadow: 0 20px 45px rgba(15, 23, 42, 0.25);
        }

        .main-header h1 {
            font-size: 42px;
            font-weight: 800;
            margin-bottom: 10px;
        }

        .main-header p {
            font-size: 17px;
            color: #dbeafe;
            margin: 0;
        }

        /* Cards */
        .card {
            background: white;
            padding: 25px;
            border-radius: 20px;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
            border: 1px solid #e5e7eb;
            margin-bottom: 22px;
        }

        .step-title {
            font-size: 22px;
            font-weight: 700;
            color: #1e3a8a;
            margin-bottom: 12px;
        }

        .step-desc {
            color: #64748b;
            font-size: 15px;
            margin-bottom: 15px;
        }

        .success-box {
            background: #ecfdf5;
            color: #065f46;
            padding: 14px 18px;
            border-radius: 14px;
            border: 1px solid #a7f3d0;
            margin-top: 10px;
            font-weight: 600;
        }

        .error-box {
            background: #fef2f2;
            color: #991b1b;
            padding: 14px 18px;
            border-radius: 14px;
            border: 1px solid #fecaca;
            margin-top: 10px;
            font-weight: 600;
        }

        .info-box {
            background: #eff6ff;
            color: #1e40af;
            padding: 14px 18px;
            border-radius: 14px;
            border: 1px solid #bfdbfe;
            margin-top: 10px;
            font-weight: 600;
        }

        .answer-box {
            background: #ffffff;
            padding: 28px;
            border-radius: 22px;
            border-left: 6px solid #4f46e5;
            box-shadow: 0 15px 35px rgba(79, 70, 229, 0.12);
            font-size: 17px;
            line-height: 1.7;
            color: #111827;
        }

        .pipeline {
            background: #0f172a;
            color: #e0e7ff;
            padding: 18px;
            border-radius: 18px;
            font-family: monospace;
            font-size: 14px;
            line-height: 1.8;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #0f172a;
        }

        section[data-testid="stSidebar"] * {
            color: #f8fafc;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #2563eb, #4f46e5);
            color: white;
            border: none;
            border-radius: 14px;
            padding: 12px 22px;
            font-weight: 700;
            box-shadow: 0 10px 25px rgba(37, 99, 235, 0.25);
            transition: 0.2s ease-in-out;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 30px rgba(37, 99, 235, 0.35);
        }

        /* Inputs */
        .stTextInput > div > div > input {
            border-radius: 14px;
            padding: 14px;
        }

        .stTextArea textarea {
            border-radius: 14px;
        }

        /* Expander */
        .streamlit-expanderHeader {
            font-weight: 700;
            color: #1e3a8a;
        }

        /* Metrics */
        div[data-testid="stMetricValue"] {
            font-size: 26px;
            font-weight: 800;
            color: #1e3a8a;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ==============================
# Header
# ==============================

st.markdown(
    """
    <div class="main-header">
        <h1>🤖 TP2 RAG avec Qdrant Cloud</h1>
        <p>
            Application intelligente pour interroger des documents PDF avec
            Qdrant Cloud, embeddings cloud et Groq Llama 3.3 70B.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==============================
# Sidebar
# ==============================

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### 🧠 Stack utilisée")
    st.write("• Qdrant Cloud")
    st.write("• Cloud Embeddings")
    st.write("• Groq Llama 3.3 70B")
    st.write("• Streamlit")
    st.write("• Python")

    st.markdown("---")

    st.markdown("### 🔁 Pipeline RAG")
    st.markdown(
        """
        <div class="pipeline">
        PDF<br>
        ↓ Extraction texte<br>
        ↓ Chunking<br>
        ↓ Embeddings<br>
        ↓ Qdrant Cloud<br>
        ↓ Retrieval<br>
        ↓ Groq LLM<br>
        ↓ Réponse finale
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.info("Importe un PDF, indexe-le, puis pose une question.")


# ==============================
# Connexion Qdrant Cloud
# ==============================

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="step-title">🔌 Connexion à la base vectorielle</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="step-desc">Vérification de la connexion avec Qdrant Cloud et création de la collection si nécessaire.</div>',
    unsafe_allow_html=True
)

try:
    create_collection_if_not_exists()
    st.markdown(
        '<div class="success-box">✅ Connexion réussie à Qdrant Cloud.</div>',
        unsafe_allow_html=True
    )
except Exception as e:
    st.markdown(
        '<div class="error-box">❌ Erreur de connexion à Qdrant Cloud.</div>',
        unsafe_allow_html=True
    )
    st.exception(e)
    st.stop()

st.markdown('</div>', unsafe_allow_html=True)


# ==============================
# Upload PDF
# ==============================

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="step-title">📄 1. Importation du document</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="step-desc">Ajoute un fichier PDF. Le système va extraire son texte puis le préparer pour le RAG.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Importer un fichier PDF",
    type=["pdf"],
    label_visibility="collapsed"
)

st.markdown('</div>', unsafe_allow_html=True)


if uploaded_file:
    # ==============================
    # Lecture PDF
    # ==============================

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="step-title">🧾 2. Extraction du texte</div>', unsafe_allow_html=True)

    with st.spinner("Lecture du PDF en cours..."):
        document_text = read_pdf(uploaded_file)

    if not document_text.strip():
        st.markdown(
            '<div class="error-box">❌ Aucun texte extrait du PDF. Vérifie que le PDF contient du texte sélectionnable.</div>',
            unsafe_allow_html=True
        )
        st.stop()

    st.markdown(
        '<div class="success-box">✅ Texte extrait avec succès.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Nom du fichier", uploaded_file.name)

    with col2:
        st.metric("Caractères extraits", len(document_text))

    with col3:
        st.metric("Taille PDF", f"{uploaded_file.size / 1024:.1f} KB")

    with st.expander("👁️ Voir un aperçu du texte extrait"):
        st.text_area(
            "Aperçu",
            document_text[:3000],
            height=220,
            label_visibility="collapsed"
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # ==============================
    # Chunking
    # ==============================

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="step-title">✂️ 3. Découpage en chunks</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="step-desc">Le texte est découpé en petits morceaux pour améliorer la recherche vectorielle.</div>',
        unsafe_allow_html=True
    )

    chunks = chunk_text(document_text)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Nombre de chunks", len(chunks))

    with col2:
        if len(chunks) > 0:
            st.metric("Taille du premier chunk", len(chunks[0]))
        else:
            st.metric("Taille du premier chunk", 0)

    if chunks:
        with st.expander("📌 Voir le premier chunk"):
            st.write(chunks[0])

    st.markdown('</div>', unsafe_allow_html=True)

    # ==============================
    # Indexation
    # ==============================

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="step-title">🗄️ 4. Indexation dans Qdrant Cloud</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="step-desc">Chaque chunk est transformé en vecteur puis stocké dans la collection Qdrant Cloud.</div>',
        unsafe_allow_html=True
    )

    if st.button("🚀 Indexer le document dans Qdrant Cloud", use_container_width=True):
        with st.spinner("Création des embeddings et stockage dans Qdrant Cloud..."):
            index_chunks(chunks, uploaded_file.name)

        st.markdown(
            '<div class="success-box">✅ Document indexé avec succès dans Qdrant Cloud.</div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)


# ==============================
# Question utilisateur
# ==============================

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="step-title">💬 5. Question sur le document</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="step-desc">Pose une question. Qdrant récupère les passages pertinents, puis Groq génère une réponse.</div>',
    unsafe_allow_html=True
)

question = st.text_input(
    "Écris ta question ici",
    placeholder="Exemple : Quel est le sujet principal du document ?",
    label_visibility="collapsed"
)

ask_button = st.button("🔍 Rechercher et générer la réponse", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)


if question and ask_button:
    # ==============================
    # Retrieval
    # ==============================

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="step-title">🔎 6. Retrieval depuis Qdrant Cloud</div>', unsafe_allow_html=True)

    with st.spinner("Recherche des passages les plus similaires..."):
        contexts = search_context(question, top_k=3)

    if not contexts:
        st.markdown(
            '<div class="error-box">❌ Aucun passage récupéré. Vérifie que le document est bien indexé.</div>',
            unsafe_allow_html=True
        )
        st.stop()

    st.markdown(
        f'<div class="info-box">📌 {len(contexts)} passages pertinents récupérés depuis Qdrant Cloud.</div>',
        unsafe_allow_html=True
    )

    for i, ctx in enumerate(contexts):
        with st.expander(
            f"Contexte {i + 1} | Source : {ctx['source']} | Score : {ctx['score']:.4f}"
        ):
            st.write(ctx["text"])

    st.markdown('</div>', unsafe_allow_html=True)

    # ==============================
    # Generation
    # ==============================

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="step-title">🤖 7. Réponse générée par Groq</div>', unsafe_allow_html=True)

    with st.spinner("Génération de la réponse avec Groq Llama 3.3 70B..."):
        answer = generate_answer(question, contexts)

    st.markdown(
        f"""
        <div class="answer-box">
            {answer}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('</div>', unsafe_allow_html=True)