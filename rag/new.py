import os

# HuggingFaceBgeEmbeddings turns text into numbers so the computer can compare text.
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

# QdrantVectorStore lets us search stored vectors and find similar text pieces.
from langchain_qdrant import QdrantVectorStore

# ChatGoogleGenerativeAI is the Gemini wrapper that answers questions.
from langchain_google_genai import ChatGoogleGenerativeAI

# ChatPromptTemplate builds the text prompt we send to the LLM.
from langchain_core.prompts import ChatPromptTemplate

# Create the embedding model for the query pipeline.
embeddings_model = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-large-en",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": False},
)

db = QdrantVectorStore.from_existing_collection(
    collection_name="learning_rag",
    embedding=embeddings_model,
    url="http://localhost:6333",
    prefer_grpc=False,
)

query = "what is the mail id"

# Relevant chunks from the vector store are the pieces most similar to the question.
docs = db.similarity_search_with_score(query=query, k=2)

# Create the Gemini model and read the API key from the environment.
# Set GOOGLE_API_KEY before running, for example:
# export GOOGLE_API_KEY="your_api_key_here"
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    api_key=os.getenv("GOOGLE_API_KEY"),
)

context = "\n\n".join(doc.page_content for doc, score in docs)

# Build a prompt that asks the model to answer using only the context.
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the context below.

Context:
{context}

Question:
{question}
""")

# Combine the prompt with the LLM to make a chain.
chain = prompt | llm

# Run the chain with the context and the question.
response = chain.invoke({
    "context": context,
    "question": query,
})

# Print the question and the answer for us to see.
print("Question:", query)
print("Answer:", response.content)