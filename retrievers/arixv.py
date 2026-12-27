
from langchain_community.retrievers import ArxivRetriever

# Create Arxiv Retriever
retriever = ArxivRetriever(
    load_max_docs=2,
    get_full_documents=True
)

# Search research papers
query = "Retrieval Augmented Generation"

docs = retriever.invoke(query)

# Print results
for doc in docs:
    print("Content:")
    print(doc.page_content[:10])

    print("Metadata:")
    print(doc.metadata)

    print("-" * 50)
