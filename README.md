# ARAG — Multi-Document Reader Chatbot

ARAG is a Streamlit application for asking questions across uploaded documents using retrieval-augmented generation (RAG). It retrieves relevant document passages from ChromaDB and uses Groq to generate answers. Optional Tavily search adds web context.

## Features

- Upload PDF, TXT, SQL, CSV, DOCX, XLSX, XLS, and JSON files.
- Split documents into chunks and embed them with Sentence Transformers.
- Persist embeddings and source metadata in ChromaDB.
- Ask follow-up questions with conversation history.
- View retrieved document sources and optional web sources.
- Adjust the number of retrieved chunks in the sidebar.

## How it works

1. Upload files and select **Process & Store Documents**.
2. LangChain loaders extract text and split it into chunks.
3. The all-MiniLM-L6-v2 model embeds chunks for storage in ChromaDB.
4. A question is rewritten using recent conversation history when available.
5. Retrieved passages and optional Tavily results are passed to the Groq model to generate an answer.

## Getting started

Install Python 3.12 or newer, then clone this repository and open its directory.

```bash
python -m venv .venv
```

Activate the environment using `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

```bash
python -m pip install -r requirements.txt 
```

Alternatively, install dependencies directly from the project file with uv.

```bash
uv sync
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Set `TAVILY_API_KEY` if you want web search. Keep your keys local.

```bash
streamlit run app.py
```

If using uv without activating the environment, run `uv run streamlit run app.py`.

## Try it

Upload `examples/project_notes.txt`, process the document, and ask “When is the next project review?” Turn off web search for a document-only example.

## Project structure

```text
app.py                  Streamlit interface and RAG workflow
src/                    Supporting experiments and document loading utilities
examples/               Synthetic sample documents
.env.example            Environment variable template
pyproject.toml          Project dependencies
```

## Data and limitations

The app stores indexed chunks locally under `data/vector_store`. Use **Clear Vector Store** to reset the shared local collection. Uploading the same files again can add duplicate chunks. Retrieved passages are sent to Groq for answer generation. With web search enabled, search queries are sent to Tavily. Avoid uploading sensitive documents unless these data flows are appropriate for your use case. Answers may be inaccurate and should be checked against the displayed sources.

## Development

Run the application from the repository root. Some Excel and JSON loaders may require additional platform-specific dependencies. Contributions and issue reports are welcome.

