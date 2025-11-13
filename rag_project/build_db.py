from langchain_community.document_loaders import TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

LORE_FILEPATH = "lore.txt" 
DB_PATH = "./chroma_db" 
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def main():
    print("Building lore database...")

    # Load the text file
    loader = TextLoader(LORE_FILEPATH)
    documents = loader.load()

    # Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    splits = text_splitter.split_documents(documents)
    
    # Initialize Ollama embeddings
    print("Initializing embeddings (Ollama)...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Build and persist the ChromaDB vector store
    print(f"Building ChromaDB and persisting to {DB_PATH}...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print("---" * 20)
    print(f"✅ Success! Lore database built in: {DB_PATH}")
    print("---" * 20)

if __name__ == "__main__":
    main()