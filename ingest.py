import os
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# ==========================================
# CONFIGURATION CONSTANTS
# ==========================================
DOCS_DIR = "./docs"
DB_PATH = "./database"
COLLECTION_NAME = "rag_master_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def load_documents(folder_path):
    """
    Scans the folder and reads text from both .txt and .pdf files.
    """
    documents = []
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"[Info] Created missing directory: {folder_path}. Add files here!")
        return documents

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        content = ""
        
        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                print(f"[Loaded TXT]: {filename}")
                
        elif filename.endswith(".pdf"):
            try:
                reader = PdfReader(file_path)
                for page_idx, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        content += page_text + "\n"
                print(f"[Loaded PDF]: {filename} ({len(reader.pages)} pages)")
            except Exception as e:
                print(f"[Error reading PDF {filename}]: {e}")
                continue

        if content.strip():
            documents.append({"id": filename, "text": content})
                
    return documents

def chunk_text(text, chunk_size=80, overlap=20):
    """Splits raw text into smaller overlapping chunks."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunks.append(" ".join(chunk_words))
    return chunks

def run_ingestion():
    print("--- STARTING ENHANCED INGESTION ---")
    
    raw_docs = load_documents(DOCS_DIR)
    if not raw_docs:
        print("[Abort] No documents found to ingest. Add a .txt or .pdf file to 'docs'.")
        return

    all_chunks = []
    for doc in raw_docs:
        doc_chunks = chunk_text(doc["text"], chunk_size=60, overlap=15)
        for idx, chunk_text_content in enumerate(doc_chunks):
            all_chunks.append({
                "id": f"{doc['id']}_chunk_{idx}",
                "text": chunk_text_content,
                "source_file": doc["id"]  # Metadata tracking the original file
            })
            
    print(f"[Process] Generated {len(all_chunks)} chunks total.")

    print(f"[Model] Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print(f"[Database] Connecting to ChromaDB at: {DB_PATH}")
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    texts = [item["text"] for item in all_chunks]
    ids = [item["id"] for item in all_chunks]
    metadatas = [{"source": item["source_file"]} for item in all_chunks]

    print("[Embedding] Converting text chunks into vector embeddings...")
    embeddings = embedding_model.encode(texts).tolist()

    print("[Storage] Saving vectors, metadata, and text into ChromaDB...")
    collection.upsert(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )
    
    print("--- INGESTION COMPLETE ---")

if __name__ == "__main__":
    run_ingestion()