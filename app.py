import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    JSONLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
)
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from tavily import TavilyClient

load_dotenv(override=True)

# ---------------- Page Setup ----------------
st.set_page_config(page_title="RAG Document Chat", page_icon="📄", layout="wide")
st.title("📄 Chat with A-RAG (Groq)")


# ---------------- Core RAG Classes ----------------
class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True)


class VectorStore:
    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./data/vector_store",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Document embeddings for RAG"},
        )

    def add_documents(
        self,
        texts: List[str],
        embeddings: Any,
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ):
        ids = [f"doc_{uuid.uuid4().hex[:8]}" for _ in range(len(texts))]
        embeddings_list = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
        if metadatas is None:
            metadatas = [{"source": "upload"} for _ in texts]
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings_list,
            metadatas=metadatas,
        )

    def clear(self):
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Document embeddings for RAG"},
        )


class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.vector_store.collection.count() == 0:
            return []
        query_embedding = self.embedding_manager.generate_embeddings([query])
        results = self.vector_store.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(top_k, self.vector_store.collection.count()),
        )
        retrieved_docs = []
        if results["documents"] and results["documents"][0]:
            for i, (doc_id, content, meta, dist) in enumerate(
                zip(
                    results["ids"][0],
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )
            ):
                retrieved_docs.append(
                    {
                        "id": doc_id,
                        "content": content,
                        "metadata": meta,
                        "similarity_score": round(1 / (1 + dist), 4),
                        "rank": i + 1,
                    }
                )
        return retrieved_docs


# ---------------- Cached Resources ----------------
@st.cache_resource
def load_embedding_manager():
    return EmbeddingManager()


@st.cache_resource
def load_vector_store():
    return VectorStore(collection_name="documents", persist_directory="./data/vector_store")


@st.cache_resource
def load_llm():
    return ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model="openai/gpt-oss-120b",  # or "openai/gpt-oss-20b" for faster speed
        temperature=0.1,
        max_tokens=1024,
    )


embedding_manager = load_embedding_manager()
vector_store = load_vector_store()
retriever = RAGRetriever(vector_store, embedding_manager)
llm = load_llm()


# ---------------- Helper Functions ----------------
def process_uploaded_files(uploaded_files, chunk_size: int = 1000, chunk_overlap: int = 200):
    all_docs = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    loader_map = {
        ".pdf": lambda p: PyPDFLoader(p),
        ".txt": lambda p: TextLoader(p, encoding="utf-8"),
        ".sql": lambda p: TextLoader(p, encoding="utf-8"),
        ".csv": lambda p: CSVLoader(file_path=p, encoding="utf-8"),
        ".docx": lambda p: Docx2txtLoader(p),
        ".xlsx": lambda p: UnstructuredExcelLoader(p, mode="elements"),
        ".xls": lambda p: UnstructuredExcelLoader(p, mode="elements"),
        ".json": lambda p: JSONLoader(file_path=p, jq_schema=".", text_content=False),
    }

    for uploaded_file in uploaded_files:
        suffix = Path(uploaded_file.name).suffix.lower()
        make_loader = loader_map.get(suffix)
        if not make_loader:
            st.warning(f"Unsupported file type skipped: {uploaded_file.name}")
            continue

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        try:
            loader = make_loader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
            all_docs.extend(docs)
        except Exception as e:
            st.error(f"Error loading {uploaded_file.name}: {e}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    if not all_docs:
        return 0

    chunks = splitter.split_documents(all_docs)
    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vector_store.add_documents(texts=texts, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def rewrite_query_with_history(query: str, chat_history: List[Dict[str, str]]) -> str:
    """Turn follow-up questions into standalone search queries."""
    if not chat_history:
        return query
    recent_history = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-6:]
    )
    rewrite_prompt = f"""Given the conversation history and the user's latest question, rewrite the latest question into a standalone search query that can be used to look up relevant information in a document database or web search. Return ONLY the rewritten query, nothing else.

Conversation History:
{recent_history}

Latest Question: {query}

Standalone Query:"""
    response = llm.invoke(rewrite_prompt)
    return response.content.strip()


def search_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Fetch reliable real-time web results using Tavily."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        st.warning("TAVILY_API_KEY not found in .env.")
        return []
    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )
        return [
            {
                "title": r.get("title", "Web Result"),
                "href": r.get("url", ""),
                "body": r.get("content", ""),
            }
            for r in response.get("results", [])
        ]
    except Exception as e:
        st.warning(f"Web search unavailable right now: {e}")
        return []


def answer_with_memory(
    query: str,
    chat_history: List[Dict[str, str]],
    top_k: int = 5,
    enable_web_search: bool = True,
):
    status = st.empty()

    # 1. Rewrite follow-up question & retrieve document chunks
    status.caption("Step 1/3: Searching documents...")
    search_query = rewrite_query_with_history(query, chat_history)
    doc_results = retriever.retrieve(search_query, top_k=top_k)

    if doc_results:
        context_parts = []
        for d in doc_results:
            source = d["metadata"].get("source", "unknown")
            page = d["metadata"].get("page", "?")
            content = d["content"]
            context_parts.append(f"Source: {source}, Page: {page}\n{content}")
        doc_context = "\n\n".join(context_parts)
    else:
        doc_context = "No relevant context found in the uploaded documents."

    # 2. Optional live web search via Tavily
    status.caption("Step 2/3: Searching web (Tavily)...")
    web_results = search_web(search_query, max_results=3) if enable_web_search else []
    if web_results:
        web_parts = []
        for r in web_results:
            title = r.get("title", "Web Result")
            href = r.get("href", "")
            body = r.get("body", "")
            web_parts.append(f"Web Source: {title} ({href})\n{body}")
        web_context = "\n\n".join(web_parts)
    else:
        web_context = "Web search disabled or no web results found."

    # 3. Include recent chat history for continuity
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-10:]
    )

    prompt = f"""Use the retrieved document context, live web search results, and conversation history to answer the user's question concisely and accurately.
Prioritize the retrieved document context when relevant. If the answer requires real-time information or is not in the uploaded documents, rely on the web search results.

Document Context:
{doc_context}

Web Search Context:
{web_context}

Conversation History:
{history_text}

User Question: {query}

Answer:"""

    status.caption("Step 3/3: Calling Groq...")
    response = llm.invoke(prompt)
    status.empty()
    return response.content.strip(), doc_results, web_results


# ---------------- Session State (Conversation Memory) ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- Sidebar: Document Upload & Controls ----------------
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "sql", "csv", "docx", "xlsx", "xls", "json"],
        accept_multiple_files=True,
    )
    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=10, value=5)
    enable_web_search = st.toggle("Enable Real-Time Web Search (Tavily)", value=True)

    if st.button("Process & Store Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            with st.spinner("Splitting, embedding, and storing chunks..."):
                num_chunks = process_uploaded_files(uploaded_files)
            st.success(f"Stored {num_chunks} chunks in ChromaDB!")

    st.divider()
    st.caption(f"Total chunks in vector store: **{vector_store.collection.count()}**")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear Vector Store", use_container_width=True):
        vector_store.clear()
        st.success("Vector store cleared.")
        st.rerun()

# ---------------- Chat Interface ----------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Document Sources"):
                for s in message["sources"]:
                    st.caption(
                        f"**{s['metadata'].get('source', 'unknown')}** "
                        f"(Page {s['metadata'].get('page', '?')}) — "
                        f"Score: `{s['similarity_score']}`"
                    )
        if message.get("web_sources"):
            with st.expander("Web Sources"):
                for w in message["web_sources"]:
                    st.caption(f"[{w.get('title', 'Link')}]({w.get('href', '')})")

if user_prompt := st.chat_input("Ask a question about your documents or anything live..."):
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply, doc_sources, web_sources = answer_with_memory(
                user_prompt,
                st.session_state.messages,
                top_k=top_k,
                enable_web_search=enable_web_search,
            )
        st.markdown(reply)
        if doc_sources:
            with st.expander("Document Sources"):
                for s in doc_sources:
                    st.caption(
                        f"**{s['metadata'].get('source', 'unknown')}** "
                        f"(Page {s['metadata'].get('page', '?')}) — "
                        f"Score: `{s['similarity_score']}`"
                    )
        if web_sources:
            with st.expander("Web Sources"):
                for w in web_sources:
                    st.caption(f"[{w.get('title', 'Link')}]({w.get('href', '')})")

    st.session_state.messages.append({"role": "user", "content": user_prompt})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "sources": doc_sources,
            "web_sources": web_sources,
        }
    )