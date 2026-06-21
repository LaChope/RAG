import os
import sys
import logging
from llama_index.core import (
    VectorStoreIndex, SimpleDirectoryReader, Settings,
    StorageContext, load_index_from_storage
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# Enable informative logging
logging.basicConfig(stream=sys.stdout, level=logging.INFO)


def main():
    PERSIST_DIR = "./storage"
    DATA_DIR = "./data"

    # Ensure data directory exists
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created '{DATA_DIR}' directory. Please place your documents there and restart.")
        return

    # 1. Connect to Local Ollama Models
    # Ollama automatically manages VRAM allocation for your RTX 3070 Ti
    Settings.llm = Ollama(
        model="llama3:8b",
        request_timeout=120.0
    )

    # Replace the embed_model setting in app.py
    Settings.embed_model = OllamaEmbedding(
        model_name="nomic-embed-text"
    )

    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

    # 2. Document Ingestion and Indexing
    if not os.path.exists(PERSIST_DIR):
        print("Parsing local data folder...")
        documents = SimpleDirectoryReader(DATA_DIR, recursive=True).load_data()

        if not documents:
            print(f"No files found in '{DATA_DIR}'. Drop files into that folder.")
            return

        index = VectorStoreIndex.from_documents(documents, show_progress=True)
        index.storage_context.persist(persist_dir=PERSIST_DIR)
    else:
        print("Loading existing database index...")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)

    # 3. Initialize Engine
    engine = index.as_query_engine(
        similarity_top_k=5,
        streaming=True
    )

    print("\nLocal NotebookLM Active. Ask questions about your documents.")
    while True:
        query = input("\nQuery (or 'exit'): ")
        if query.lower() == 'exit':
            break
        if not query.strip():
            continue

        try:
            response = engine.query(query)
            for token in response.response_gen:
                print(token, end="", flush=True)
            print()
        except Exception as e:
            print(f"\nExecution error: {e}")


if __name__ == "__main__":
    main()