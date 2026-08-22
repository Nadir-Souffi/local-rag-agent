import chromadb
from sentence_transformers import SentenceTransformer
import ollama

DB_PATH = "./database"
COLLECTION_NAME = "rag_master_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "phi4-mini"

def interactive_query():
    print("[System] Loading local embedding model and database...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    
    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print("[Error] Collection not found! Please run 'python ingest.py' first.")
        return

    print("\n==========================================")
    print(" LOCAL RAG TERMINAL READY ")
    print("==========================================")
    
    while True:
        # Get live prompt from user input
        user_question = input("\n[Your Question (or type 'exit' to quit)]: ").strip()
        if user_question.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
        if not user_question:
            continue

        # Optional file target filter
        target_file = input("[Target Specific File Name e.g. sample.txt, or press Enter to search all]: ").strip()

        print("[Retrieval] Searching database...")
        query_embedding = embedding_model.encode([user_question]).tolist()

        # Build filter condition if a specific file was requested
        where_filter = {"source": target_file} if target_file else None

        try:
            search_results = collection.query(
                query_embeddings=query_embedding,
                n_results=2,
                where=where_filter
            )
        except Exception as e:
            print(f"[Search Error]: {e}")
            continue

        retrieved_chunks = search_results['documents'][0] if search_results['documents'] else []
        
        if not retrieved_chunks:
            print("\n[Result]: No relevant context found (check if your file name filter was correct).")
            continue

        print(f"[Success] Found {len(retrieved_chunks)} relevant chunk(s). Generating response...")
        combined_context = "\n\n---\n\n".join(retrieved_chunks)

        # Dynamic prompt structuring
        prompt = f"""You are a precise AI assistant. Answer the question using ONLY the provided context. Do not guess or add outside information. If the exact answer is missing, output ONLY: "I don't know based on the provided documents."

Context Information:
{combined_context}

User Question: {user_question}
"""

        response = ollama.chat(
            model=OLLAMA_MODEL_NAME, 
            messages=[{'role': 'user', 'content': prompt}]
        )
        
        print("\n------------------------------------------")
        print("AI RESPONSE:")
        print("------------------------------------------")
        print(response['message']['content'])
        print("------------------------------------------")

if __name__ == "__main__":
    interactive_query()