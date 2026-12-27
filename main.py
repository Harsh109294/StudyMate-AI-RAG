
import os
from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


# Load environment variables
load_dotenv()

# Use GEMINI_API_KEY from .env
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")


# Initialize Gemini Embedding Model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# Connect to ChromaDB
vectorstore = Chroma(
    persist_directory="chroma_db",
    collection_name="rag_collection",
    embedding_function=embedding_model
)


# Create MMR Retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


# Initialize Gemini LLM
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


# Create Prompt Template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI assistant. Answer the question "
        "using the given context. If the answer is not in the "
        "context, clearly say that you don't know."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}"
    )
])


# Continuous Question-Answer Loop
while True:

    query = input("\nYou: ")

    if query.strip() == "0":
        print("Chat ended!")
        break

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    # Extract context from documents
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Create final prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate answer using Gemini
    response = model.invoke(final_prompt)

    # Display answer
    print("\nAI:")

    if isinstance(response.content, str):
        print(response.content)
    else:
        for item in response.content:
            if isinstance(item, dict) and item.get("type") == "text":
                print(item["text"])
