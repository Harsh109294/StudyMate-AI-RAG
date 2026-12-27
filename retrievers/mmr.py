
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Create embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Connect to existing ChromaDB
vectorstore = Chroma(
    collection_name="rag_collection",
    embedding_function=embedding_model,
    persist_directory="chroma_db"
)

# Create MMR retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# Search query
query = "What is GRU?"

docs = retriever.invoke(query)

# Print results
for doc in docs:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 50)
