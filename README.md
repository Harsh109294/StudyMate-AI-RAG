
# 📚 StudyMate AI - RAG Based Study Assistant

An AI-powered study assistant that allows users to upload PDF books and notes and ask questions based on their uploaded documents.

StudyMate AI uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from documents and generate contextual answers using Google Gemini.

## 🚀 Features

- 📄 Upload PDF books and study notes.
- 🧠 Extract and split documents into smaller chunks.
- 🔍 Semantic document retrieval using ChromaDB.
- 🤖 AI-powered answers using Google Gemini.
- 💬 Interactive chat interface built with Streamlit.
- 📌 View source documents and page numbers.
- 📚 Support for PDF, TXT and Markdown files.
- 🔎 MMR-based retrieval for relevant document chunks.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | User interface |
| LangChain | RAG workflow |
| Google Gemini | LLM and embeddings |
| ChromaDB | Vector database |
| HuggingFace | Not currently used |

## 🏗️ Project Structure

```text
RAG project/
│
├── app.py
├── main.py
├── create_database.py
├── requirements.txt
├── .env
├── .gitignore
│
├── chroma_db/
│
├── document loaders/
│   ├── gru.pdf
│   ├── notes.txt
│   ├── pdf.py
│   └── test.py
│
├── retrievers/
│   ├── arixv.py
│   ├── mmr.py
│   └── multiquery.py
│
└── vector store/
    └── db.py
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Harsh109294/StudyMate-AI-RAG.git
cd StudyMate-AI-RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get your API key from:

https://aistudio.google.com/app/apikey

### 5. Run the application

```bash
streamlit run app.py
```

The application will open at:

```text
http://localhost:8501
```

## 🔄 How It Works

1. User uploads PDF books or notes.
2. PyPDFLoader extracts text from PDF documents.
3. RecursiveCharacterTextSplitter divides text into chunks.
4. Gemini Embeddings convert chunks into vector representations.
5. ChromaDB stores the generated vectors.
6. User asks a question through the Streamlit interface.
7. MMR Retriever retrieves relevant document chunks.
8. Gemini generates an answer using the retrieved context.
9. Relevant source documents and page numbers are displayed.

## 🔐 Environment Variables

Never upload your `.env` file or API keys to GitHub.

Example:

```env
GEMINI_API_KEY=your_api_key
```

## 👨‍💻 Author

**Harsh Chauhan**

GitHub: https://github.com/Harsh109294

---

⭐ If you find this project useful, consider giving it a star!
