from groq import Groq
import streamlit as st
from config import GROQ_MODEL_NAME


@st.cache_resource
def get_groq_client():
    client = Groq(
        api_key=st.secrets["GROQ_API_KEY"]
    )
    return client


def generate_answer(question, contexts):
    client = get_groq_client()

    context_text = ""

    for i, ctx in enumerate(contexts):
        context_text += f"\n[Contexte {i + 1} | Source : {ctx['source']}]\n"
        context_text += ctx["text"]
        context_text += "\n"

    prompt = f"""
Tu es un assistant RAG.

Tu dois répondre uniquement à partir du contexte fourni.
Si l'information n'existe pas dans le contexte, réponds :
"Information non trouvée dans le document."

Contexte :
{context_text}

Question :
{question}

Réponse claire :
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content