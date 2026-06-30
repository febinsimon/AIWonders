# We use Path to create and manage file paths in a simple way.
from pathlib import Path

# PyPDFLoader reads text from PDF files and turns each PDF into document objects.
from langchain_community.document_loaders import PyPDFLoader

# HuggingFaceBgeEmbeddings turns text into numbers so the computer can compare text.
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

# RecursiveCharacterTextSplitter breaks long text into smaller chunks.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# QdrantVectorStore stores the text vectors in a searchable database.
from langchain_qdrant import QdrantVectorStore

# List all PDF files you want to load and index.
pdf_paths = [
    Path("/Users/febinsimon/Python/rag/Febin_Simon_Resume.pdf")
    # If you have more PDFs, add them here below:
    # Path("/Users/febinsimon/Python/rag/another.pdf"),
    # Path("/Users/febinsimon/Python/rag/more.pdf"),
]

# Start with an empty list where we will store all the documents from all PDFs.
all_docs = []

# For each PDF file path in the list:
for pdf_path in pdf_paths:
    # Create a loader that can read the PDF file.
    loader = PyPDFLoader(file_path=pdf_path)
    # loader.load() returns a list of document pages from the PDF.
    all_docs.extend(loader.load())

# Create a splitter that makes chunks of about 1000 characters.
# It also keeps 200 characters overlapping so nearby text does not lose context.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(all_docs)

# Print a message so we know the PDF files were loaded and split successfully.
print("data loaded and split into chunks")

embeddings_model = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-large-en",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": False},
)

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    url="http://localhost:6333",
    collection_name="learning_rag"
)