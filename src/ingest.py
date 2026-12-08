import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "data"
DB_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"


def ensure_sample_document() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.listdir(DATA_DIR):
        sample_path = os.path.join(DATA_DIR, "politica_arquitectura_ia.txt")
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write(
                "Manual de Gobernanza de IA y Datos 2026.\n"
                "1. Privacidad: Todo documento confidencial debe procesarse con modelos locales "
                "sin enviar payloads a APIs publicas externas.\n"
                "2. Estandar MLOps: Los modelos productivos requieren versionamiento, monitoreo de "
                "data drift mensual y explicabilidad mediante SHAP antes de pasar a produccion.\n"
                "3. SLA de Inferencia: Las APIs sincronas deben responder en menos de 300ms (P95).\n"
            )
        print(f"Documento de prueba creado automaticamente en {sample_path}")


def build_vector_store() -> None:
    ensure_sample_document()
    docs = []
    for fname in os.listdir(DATA_DIR):
        fpath = os.path.join(DATA_DIR, fname)
        if fname.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(fpath).load())
        elif fname.lower().endswith((".txt", ".md")):
            docs.extend(TextLoader(fpath, encoding="utf-8").load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)
    print(f"Indexacion completada: {len(chunks)} fragmentos almacenados en '{DB_DIR}/'.")


if __name__ == "__main__":
    build_vector_store()
