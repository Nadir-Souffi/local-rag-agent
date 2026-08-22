import os

# ==========================================
# PATHS
# ==========================================
DB_PATH = "./database"
DOCS_PATH = "./docs"
HISTORY_FILE = os.path.join(DB_PATH, "chat_history.json")
LOGO_PATH = "./assets/logo.png"

# ==========================================
# MODELS
# ==========================================
COLLECTION_NAME = "rag_master_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "llama3.1"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ==========================================
# CONTEXT / CHUNKING
# ==========================================
# Ollama caps context at 2048 tokens unless told otherwise. Raise this as
# far as your VRAM allows - it's the single biggest lever for how much of a
# document can be answered in one pass before map-reduce is needed at all.
NUM_CTX = 8192
CHUNK_SIZE_WORDS = 220
CHUNK_OVERLAP_WORDS = 50

# ==========================================
# RETRIEVAL
# ==========================================
RETRIEVER_K = 8              # final chunks handed to the LLM after rerank
RRF_CANDIDATE_POOL = 20      # candidates pulled from vector+BM25 before rerank narrows them down

# Roughly 4 chars/token in English; ~20k chars leaves headroom under an
# 8192-token context once the system prompt and generation budget are
# accounted for. Scale this up if you raise NUM_CTX.
MAX_CONTEXT_CHARS = 20000

# ==========================================
# MAP-REDUCE (full-document requests too big for one pass)
# ==========================================
MAP_CHUNK_WORDS = 700
MAP_REDUCE_MAX_WORKERS = 3  # concurrent map calls to Ollama; lower if your server can't handle parallel requests