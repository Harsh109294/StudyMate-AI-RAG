from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(page_content="Artificial Intelligence enables machines to perform tasks that normally require human intelligence." , metadata={"source":"AI_book"}),
    Document(page_content="Machine Learning allows computers to learn patterns from data and make predictions." , metadata ={"source":"DataScience_book"}),
    Document(page_content="RAG combines document retrieval with Large Language Models to generate context-aware answers." , metadata={"source":"DL_book"}),
    ]

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vectorstore = Chroma.from_documents(
    documents = docs ,
    embedding = embedding_model,
    persist_directory="chroma_db"
)

result = vectorstore.similarity_search("what is used for large language model?" , k=2)

for r in result:
    print(r.page_content)
    print(r.metadata)

retriever = vectorstore.as_retriever()

docs = retriever.invoke("explain large language model")

for d in docs:
    print(d.page_content)