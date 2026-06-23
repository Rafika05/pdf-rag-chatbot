import os
import tempfile

import streamlit as st

from dotenv import load_dotenv
from pymongo import MongoClient

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch

from styles import css

from chat_ui import (
    render_header,
    render_chat_history,
    render_sources
)

from rag_chain import build_rag_chain

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

st.set_page_config(
    page_title="PDF Assistant",
    page_icon="🤖",
    layout="wide"
)

st.markdown(
    css,
    unsafe_allow_html=True
)

# -----------------------
# Session State
# -----------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded" not in st.session_state:
    st.session_state.uploaded = False

# -----------------------
# Header
# -----------------------

render_header()

# -----------------------
# Clear Chat
# -----------------------

col1, col2 = st.columns([8, 1])

with col2:

    if st.button("🗑"):

        st.session_state.messages = []

        st.session_state.chat_history = []

        st.rerun()

# -----------------------
# Upload PDF
# -----------------------

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file and not st.session_state.uploaded:

    with st.spinner("Processing PDF..."):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.getvalue())

            pdf_path = tmp.name

        loader = PyPDFLoader(pdf_path)

        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=500
        )

        split_docs = splitter.split_documents(docs)

        client = MongoClient(MONGO_URI)

        db = client["rag_db"]

        collection = db["documents"]

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_store = MongoDBAtlasVectorSearch(
            collection=collection,
            embedding=embeddings,
            index_name="vector_index"
        )

        vector_store.add_documents(
            split_docs
        )

        st.session_state.uploaded = True

        st.success(
            "PDF uploaded successfully!"
        )

# -----------------------
# Display Chat
# -----------------------

render_chat_history(
    st.session_state.messages
)

rag_chain = build_rag_chain()

# -----------------------
# Chat Input
# -----------------------

user_query = st.chat_input(
    "Type your message..."
)

if user_query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    render_user = {
        "role": "user",
        "content": user_query
    }

    with st.spinner("Thinking..."):

        response = rag_chain.invoke(
            {
                "input": user_query,
                "chat_history": st.session_state.chat_history
            }
        )

    answer = response["answer"]

    source_docs = response["context"]

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    st.session_state.chat_history.extend(
        [
            HumanMessage(
                content=user_query
            ),
            AIMessage(
                content=answer
            )
        ]
    )

    render_sources(
        source_docs
    )

    st.rerun()