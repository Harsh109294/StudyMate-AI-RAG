from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/gru.pdf")

docs = data.load()

print(docs)