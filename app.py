
import os
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ----------------------------------
# CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

.stApp {
    background: #0E1117;
    color: #F5F5F5;
}

[data-testid="stSidebar"] {
    background: #151923;
    border-right: 1px solid #292F3D;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #FFFFFF;
}

.subtitle {
    color: #A0A7B5;
    font-size: 15px;
}

.feature-card {
    background: #191F2B;
    border: 1px solid #303849;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 12px;
}

div.stButton > button {
    background: #8B5CF6;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

div.stButton > button:hover {
    background: #7442DD;
    color: white;
}

[data-testid="stChatMessage"] {
    background: #191F2B;
    border: 1px solid #303849;
    border-radius: 12px;
    padding: 14px;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# LOAD ENVIRONMENT
# ----------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# ----------------------------------
# INITIALIZE MODELS
# ----------------------------------

@st.cache_resource
def initialize_models():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        collection_name="rag_collection",
        embedding_function=embeddings
    )

    return embeddings, llm, vectorstore


# ----------------------------------
# SESSION STATE
# ----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = set()


# ----------------------------------
# DOCUMENT PROCESSING
# ----------------------------------

def process_documents(files, vectorstore):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )

    processed = 0

    for uploaded_file in files:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(file_bytes).hexdigest()

        if file_hash in st.session_state.uploaded_files:
            continue

        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        if suffix == ".pdf":

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(file_bytes)
                temp_path = temp_file.name

            try:
                loader = PyPDFLoader(temp_path)
                documents = loader.load()
            finally:
                os.remove(temp_path)

        elif suffix in [".txt", ".md"]:

            text = file_bytes.decode("utf-8", errors="replace")

            from langchain_core.documents import Document

            documents = [
                Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name
                    }
                )
            ]

        else:
            continue

        chunks = splitter.split_documents(documents)

        for index, chunk in enumerate(chunks):
            chunk.metadata["source"] = uploaded_file.name
            chunk.metadata["file_hash"] = file_hash

        if chunks:

            ids = [
                f"{file_hash}_{index}"
                for index in range(len(chunks))
            ]

            vectorstore.add_documents(
                documents=chunks,
                ids=ids
            )

            st.session_state.uploaded_files.add(file_hash)
            processed += 1

    return processed


# ----------------------------------
# GENERATE ANSWER
# ----------------------------------

def generate_answer(question, vectorstore, llm):

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    docs = retriever.invoke(question)

    if not docs:
        return "I could not find relevant information in your uploaded documents.", []

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are StudyMate AI, a helpful study assistant.

            Answer the student's question using the provided context.
            Explain concepts in simple language.
            If the answer is not available in the context,
            clearly tell the student."""
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}"
        )
    ])

    final_prompt = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(final_prompt)

    if isinstance(response.content, str):
        answer = response.content
    else:
        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict)
            and item.get("type") == "text"
        )

    sources = []

    for doc in docs:

        source = doc.metadata.get("source", "Unknown document")
        page = doc.metadata.get("page")

        if page is not None:
            sources.append(f"{source} | Page {page + 1}")
        else:
            sources.append(source)

    return answer, list(dict.fromkeys(sources))


# ----------------------------------
# SIDEBAR
# ----------------------------------

with st.sidebar:

    st.markdown("## 📚 StudyMate AI")
    st.caption("Your personal AI learning assistant")

    st.divider()

    st.markdown("### Upload your documents")

    uploaded_files = st.file_uploader(
        "Upload books and notes",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Upload PDF books, TXT notes or Markdown files."
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload at least one document.")

        else:

            if not api_key:
                st.error("GEMINI_API_KEY is missing in your .env file.")

            else:
                with st.spinner("Processing your documents..."):

                    try:
                        _, _, vectorstore = initialize_models()

                        count = process_documents(
                            uploaded_files,
                            vectorstore
                        )

                        if count:
                            st.success(
                                f"{count} document(s) processed successfully!"
                            )
                        else:
                            st.info(
                                "These documents were already processed."
                            )

                    except Exception as error:
                        st.error(f"Processing failed: {error}")

    st.divider()

    st.markdown("### Supported files")

    st.write("📕 PDF Books")
    st.write("📝 TXT Notes")
    st.write("📄 Markdown Notes")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ----------------------------------
# MAIN DASHBOARD
# ----------------------------------

st.markdown(
    '<div class="main-title">StudyMate AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Learn smarter. Ask questions. Understand everything.</div>',
    unsafe_allow_html=True
)

st.write("")


# ----------------------------------
# WELCOME SCREEN
# ----------------------------------

if not st.session_state.messages:

    st.markdown("## Welcome to your personal AI study assistant!")

    st.markdown(
        "Upload your books and notes from the sidebar. "
        "Then ask questions and get answers based on your documents."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>📚 Upload</h3>
            <p>Add your books and study notes.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 Understand</h3>
            <p>Get simple explanations from your material.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>💬 Ask</h3>
            <p>Chat with your uploaded documents.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Try asking")

    suggestions = [
        "Explain GRU in simple words",
        "What are the advantages of GRU?",
        "Explain the difference between GRU and LSTM"
    ]

    for suggestion in suggestions:
        st.write("• " + suggestion)


# ----------------------------------
# DISPLAY CHAT HISTORY
# ----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View sources"):
                for source in message["sources"]:
                    st.write("📄", source)


# ----------------------------------
# CHAT INPUT
# ----------------------------------

question = st.chat_input("Ask anything about your books and notes...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if not api_key:
            st.error("GEMINI_API_KEY is missing in your .env file.")

        else:
            try:

                with st.spinner("StudyMate is thinking..."):

                    _, llm, vectorstore = initialize_models()

                    answer, sources = generate_answer(
                        question,
                        vectorstore,
                        llm
                    )

                st.markdown(answer)

                if sources:
                    with st.expander("View sources"):
                        for source in sources:
                            st.write("📄", source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:
                st.error(f"Something went wrong: {error}")
