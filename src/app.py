import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

SYSTEM_PROMPT = """Eres un asistente tecnico riguroso. Responde UNICAMENTE usando el contexto proporcionado.
Si la respuesta no esta en el contexto, indica claramente que no cuentas con esa informacion en la base documental.

Contexto recuperado:
{context}
"""

st.set_page_config(page_title="Local RAG Assistant", layout="centered")
st.title("🔒 Agente RAG 100% Local")
st.caption("Consultas privadas sobre documentos locales con Ollama + ChromaDB")


@st.cache_resource
def load_resources():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)
    return vectorstore, llm


vectorstore, llm = load_resources()
query = st.chat_input("Haz una pregunta sobre tus documentos en /data...")

if query:
    st.chat_message("user").write(query)
    retrieved_docs = vectorstore.similarity_search(query, k=3)
    context_text = "\n\n---\n\n".join([d.page_content for d in retrieved_docs])

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm

    with st.chat_message("assistant"):
        with st.spinner("Analizando repositorio local..."):
            response = chain.invoke({"context": context_text, "question": query})
            st.write(response.content)

            with st.expander("📄 Fuentes y fragmentos utilizados"):
                for i, doc in enumerate(retrieved_docs, 1):
                    src = doc.metadata.get("source", "desconocido")
                    page = doc.metadata.get("page", "N/A")
                    st.markdown(f"**[{i}] Archivo:** `{src}` (Pag: {page})")
                    st.caption(doc.page_content)
