\# Asistente de IA Generativa con RAG



Agente conversacional con arquitectura \*\*Retrieval-Augmented Generation (RAG)\*\* ejecutado 100% en entorno local. Permite interrogar repositorios de documentos PDF y texto con citación de fuentes, sin exponer datos confidenciales a APIs externas ni incurrir en costos por token.



!\[RAG Demo](assets/rag\_demo.png)



\## Arquitectura Técnica

\- \*\*Ingesta y Vectorización (`src/ingest.py`):\*\* Fragmentación semántica (\*chunking\*) e indexación vectorial persistente en \*\*ChromaDB\*\* utilizando `nomic-embed-text`.

\- \*\*Inferencia y Trazabilidad (`src/app.py`):\*\* Orquestación con \*\*LangChain\*\* + \*\*Ollama\*\* (`llama3.2`) e interfaz conversacional en \*\*Streamlit\*\* con despliegue de fragmentos y páginas citadas.



\## Requisitos Previos (Motor LLM Local)

`ollama pull llama3.2`  

`ollama pull nomic-embed-text`



\## Instalación y Ejecución

`pip install -r requirements.txt`  

`python src/ingest.py`  

`streamlit run src/app.py`



