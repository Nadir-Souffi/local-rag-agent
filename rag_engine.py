import os
import re
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama

from config import (
    DB_PATH, DOCS_PATH, COLLECTION_NAME,
    EMBEDDING_MODEL_NAME, OLLAMA_MODEL_NAME, RERANK_MODEL_NAME,
    NUM_CTX, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS,
    RETRIEVER_K, RRF_CANDIDATE_POOL, MAX_CONTEXT_CHARS,
    MAP_CHUNK_WORDS, MAP_REDUCE_MAX_WORKERS,
)

# ==========================================
# 1. UTILITIES & PATTERN MATCHING
# ==========================================
TOKEN_PATTERN = re.compile(r'\w+')
FILENAME_PATTERN = re.compile(r'([a-zA-Z0-9_\-]+\.(?:txt|pdf|md|csv|json|py|js|html|css|cpp|c|h))', re.IGNORECASE)

GREETING_PATTERN = re.compile(
    r'^\s*(hi|hello|hey|yo|sup|wassup|howdy|greetings|'
    r'good\s+(morning|afternoon|evening)|'
    r'thanks|thank\s+you|thx|ty|bye|goodbye|see\s+ya|'
    r'ok|okay|sure|alright|cool|nice|awesome|great|got\s+it|'
    r'yep|yeah|yes|no|nope)\b',
    re.IGNORECASE
)

CASUAL_FILLER_WORDS = {
    "hey", "hi", "hello", "yo", "sup", "wassup", "howdy", "bro", "man",
    "dude", "lol", "haha", "hehe", "thanks", "thank", "you", "ty", "bye",
    "ok", "okay", "cool", "nice", "there", "whats", "what's", "up",
    "good", "morning", "afternoon", "evening", "night", "yeah", "yep",
    "sure", "alright", "great", "awesome",
}

INFO_SEEKING_KEYWORDS = {
    "file", "files", "doc", "docs", "document", "documents", "content",
    "contents", "explain", "summarize", "summary", "tell", "search",
    "find", "read", "show", "txt", "pdf", "csv", "md", "json", "code",
    "function", "class", "script", "about", "info", "information", "know",
    "says", "say", "have", "dataset", "data", "method", "methodology",
}

FULL_DOC_INTENT_WORDS = {
    "summarize", "summary", "overview", "breakdown", "entire", "whole",
    "complete", "full", "explain", "analyze",
}

DOC_INDICATORS = {
    "file", "files", "doc", "docs", "document", "documents", "pdf", "txt", "csv", 
    "md", "json", "codebase", "paper", "report", "content", "contents", "section", 
    "page", "summary", "summarize", "find", "search", "according", "mentioned",
    "extract", "read", "index", "dataset", "table", "appendix"
}

UNLOCK_PHRASES = {
    "ignore document", "ignore doc", "general question", "switch topic", 
    "unlock doc", "reset focus", "forget the file", "forget document", "never mind the doc"
}

PRONOUN_REFERENTIALS = {"it", "this", "that", "here", "above"}


def tokenize_fast(text: str):
    return TOKEN_PATTERN.findall(text.lower())


def is_casual_message(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True

    words = tokenize_fast(stripped)
    if not words:
        return True

    has_question_mark = "?" in stripped
    has_info_keyword = any(w in INFO_SEEKING_KEYWORDS for w in words)

    if has_question_mark or has_info_keyword:
        return False

    if len(words) <= 4:
        return True

    return all(w in CASUAL_FILLER_WORDS for w in words)


def normalize_source(filename: str) -> str:
    return os.path.basename(filename).strip().lower()


def resolve_actual_filename(normalized_filename: str):
    if not normalized_filename or not os.path.exists(DOCS_PATH):
        return None
    for f in os.listdir(DOCS_PATH):
        if f.lower() == normalized_filename.lower():
            return f
    return None


def fuzzy_match_filename(query: str):
    if not os.path.exists(DOCS_PATH):
        return None
    query_words = set(tokenize_fast(query))
    if not query_words:
        return None

    for f in os.listdir(DOCS_PATH):
        stem = os.path.splitext(f)[0].lower()
        stem_words = set(re.split(r'[_\-\s]+', stem))
        if stem_words & query_words:
            return f
    return None


def only_document_in_docs():
    if not os.path.exists(DOCS_PATH):
        return None
    valid_exts = (".txt", ".pdf", ".md", ".py", ".json", ".csv")
    files = [f for f in os.listdir(DOCS_PATH) if f.endswith(valid_exts)]
    return files[0] if len(files) == 1 else None


def chunk_text(content: str, chunk_size_words=CHUNK_SIZE_WORDS, overlap_words=CHUNK_OVERLAP_WORDS):
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if p.strip()]
    if not paragraphs:
        paragraphs = [content.strip()]

    chunks = []
    current_words = []

    for para in paragraphs:
        para_words = para.split()
        if len(para_words) > chunk_size_words:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []
            for i in range(0, len(para_words), chunk_size_words - overlap_words):
                chunks.append(" ".join(para_words[i:i + chunk_size_words]))
            continue

        if len(current_words) + len(para_words) > chunk_size_words:
            chunks.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words else []

        current_words.extend(para_words)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def extract_pdf_text(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""
    for page_num, page in enumerate(reader.pages, start=1):
        t = page.extract_text()
        if t and t.strip():
            text += f"\n\n[Page {page_num}]\n{t}"
    return text


def is_empty_result(text: str) -> bool:
    return not text or "no relevant database entries found" in text.lower()


def is_not_found(text: str) -> bool:
    if not text:
        return True
    lowered = text.lower()
    return "not found" in lowered or "unsupported" in lowered


# ==========================================
# 2. VECTOR DB & BM25 SETUP
# ==========================================
embeddings = SentenceTransformerEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={'trust_remote_code': True}
)

vectorstore = Chroma(
    persist_directory=DB_PATH,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
)

reranker_model = CrossEncoder(RERANK_MODEL_NAME)

bm25_index = None
bm25_documents = []


def clear_database():
    global vectorstore, bm25_index, bm25_documents
    try:
        collection = vectorstore._collection
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)
        bm25_index = None
        bm25_documents = []
        return True
    except Exception as e:
        print(f"[ERROR] Failed to clear database: {e}")
        return False


def build_bm25_index(collection):
    global bm25_index, bm25_documents
    data = collection.get(include=["documents", "metadatas"])
    if not data or not data["documents"]:
        bm25_index = None
        bm25_documents = []
        return

    bm25_documents = []
    tokenized_corpus = []

    for doc, meta in zip(data["documents"], data["metadatas"]):
        source = meta.get("source", "unknown") if meta else "unknown"
        bm25_documents.append({"content": doc, "source": source})
        tokenized_corpus.append(tokenize_fast(doc))

    if tokenized_corpus:
        bm25_index = BM25Okapi(tokenized_corpus)


def auto_sync_docs(collection, embedding_model_encoder):
    if not os.path.exists(DOCS_PATH):
        os.makedirs(DOCS_PATH)
        return

    valid_exts = (".txt", ".pdf", ".md", ".py", ".json", ".csv")
    disk_files = [f for f in os.listdir(DOCS_PATH) if f.endswith(valid_exts)]

    try:
        existing_data = collection.get(include=["metadatas"])
    except Exception:
        clear_database()
        existing_data = collection.get(include=["metadatas"])

    indexed_hash_by_source = {}
    if existing_data and existing_data["metadatas"]:
        for meta in existing_data["metadatas"]:
            if meta and "source" in meta:
                indexed_hash_by_source[meta["source"]] = meta.get("content_hash")

    for filename in disk_files:
        file_path = os.path.join(DOCS_PATH, filename)
        source_key = normalize_source(filename)

        if filename.endswith(".pdf"):
            try:
                content = extract_pdf_text(file_path)
            except Exception:
                continue
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

        if not content.strip():
            continue

        content_hash = hashlib.md5(content.encode()).hexdigest()

        if indexed_hash_by_source.get(source_key) == content_hash:
            continue

        try:
            collection.delete(where={"source": source_key})
        except Exception:
            pass

        chunks = chunk_text(content)
        ids = [f"{source_key}_chunk_{idx}_{content_hash[:6]}" for idx in range(len(chunks))]
        metadatas = [{"source": source_key, "content_hash": content_hash} for _ in chunks]
        embeddings_list = embedding_model_encoder.encode(chunks, show_progress_bar=False).tolist()

        collection.upsert(documents=chunks, embeddings=embeddings_list, ids=ids, metadatas=metadatas)

    build_bm25_index(collection)


# ==========================================
# 3. HYBRID SEARCH & CROSS-ENCODER RERANK
# ==========================================
def reciprocal_rank_fusion(vector_results, bm25_results, k=60, pool_size=RRF_CANDIDATE_POOL):
    scores = {}

    for rank, doc in enumerate(vector_results):
        key = (doc.page_content, doc.metadata.get("source", "unknown"))
        scores[key] = scores.get(key, 0) + (1.0 / (k + rank + 1))

    for rank, item in enumerate(bm25_results):
        key = (item["content"], item["source"])
        scores[key] = scores.get(key, 0) + (1.0 / (k + rank + 1))

    sorted_keys = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:pool_size]
    return [key for key, _score in sorted_keys]


def rerank_candidates(query: str, candidates: list, top_n: int = RETRIEVER_K):
    if not candidates:
        return []

    pairs = [[query, content] for content, _source in candidates]
    scores = reranker_model.predict(pairs)

    scored = list(zip(scores, candidates))
    scored.sort(key=lambda x: x[0], reverse=True)
    
    # Take top scored candidates (with safety fallback to raw candidates if needed)
    top = scored[:top_n]

    return [f"[Source File: {source}]\n{content}" for _score, (content, source) in top]


def execute_hybrid_search(query: str, source_filter: str = None) -> str:
    source_filter = normalize_source(source_filter) if source_filter else None

    def _fetch_vector():
        if source_filter:
            return vectorstore.similarity_search(query, k=RRF_CANDIDATE_POOL, filter={"source": source_filter})
        return vectorstore.similarity_search(query, k=RRF_CANDIDATE_POOL)

    def _fetch_bm25():
        if not (bm25_index and bm25_documents):
            return []
        tokenized_query = tokenize_fast(query)
        top_indices = bm25_index.get_top_n(tokenized_query, range(len(bm25_documents)), n=RRF_CANDIDATE_POOL)
        hits = []
        for idx in top_indices:
            doc_item = bm25_documents[idx]
            if source_filter and doc_item["source"] != source_filter:
                continue
            hits.append(doc_item)
        return hits

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_vector = executor.submit(_fetch_vector)
        future_bm25 = executor.submit(_fetch_bm25)
        vector_docs = future_vector.result()
        bm25_hits = future_bm25.result()

    candidate_pool = reciprocal_rank_fusion(vector_docs, bm25_hits)
    if not candidate_pool:
        return "No relevant database entries found."

    reranked_chunks = rerank_candidates(query, candidate_pool, top_n=RETRIEVER_K)
    if not reranked_chunks:
        return "No relevant database entries found."

    return "\n\n---\n\n".join(reranked_chunks)


# ==========================================
# 4. LLM & CONDENSER
# ==========================================
plain_llm = ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0, num_ctx=NUM_CTX)


def condense_query_if_needed(user_query: str, chat_history: list, active_doc: str = None) -> str:
    if not chat_history or len(chat_history) < 2:
        return user_query

    if FILENAME_PATTERN.search(user_query) or len(user_query.split()) > 15:
        return user_query

    recent_history_text = ""
    for msg in chat_history[-4:]:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        recent_history_text += f"{role}: {msg.content[:200]}\n"

    doc_hint = f"Focus search on document: {active_doc}" if active_doc else "Search across all docs."

    prompt = [
        SystemMessage(content=(
            f"Rewrite the follow-up question into a standalone search query. {doc_hint} "
            "Output ONLY the standalone search query, with zero meta commentary."
        )),
        HumanMessage(content=f"CHAT HISTORY:\n{recent_history_text}\n\nFOLLOW-UP QUESTION: {user_query}")
    ]
    try:
        rewritten = plain_llm.invoke(prompt).content.strip()
        if rewritten and len(rewritten) > 3 and "standalone" not in rewritten.lower():
            return rewritten
    except Exception:
        pass
    return user_query


# ==========================================
# 5. MAP-REDUCE & SMART ROUTING
# ==========================================
def route_user_query(user_query: str, active_doc: str = None):
    stripped_lower = user_query.strip().lower()

    # 1. Explicit user command to drop document focus
    if any(phrase in stripped_lower for phrase in UNLOCK_PHRASES):
        return "UNLOCK", None

    # 2. Greetings & casual chatter
    if GREETING_PATTERN.match(user_query.strip()) or is_casual_message(user_query):
        return "CHAT", None

    # 3. Explicit filename in prompt
    fn_match = FILENAME_PATTERN.search(user_query)
    if fn_match:
        return "SPECIFIC_DOC", fn_match.group(1)

    # 4. Fuzzy filename match
    words = set(tokenize_fast(user_query))
    fuzzy = fuzzy_match_filename(user_query)
    if fuzzy and (words & INFO_SEEKING_KEYWORDS or words & DOC_INDICATORS):
        return "SPECIFIC_DOC", fuzzy

    has_doc_indicator = bool(words & DOC_INDICATORS)

    # 5. Active Document locked: evaluate if prompt targets it
    if active_doc:
        is_referential = bool(words & PRONOUN_REFERENTIALS) and len(words) <= 12
        if has_doc_indicator or is_referential or _looks_like_full_doc_request(user_query):
            return "SPECIFIC_DOC", active_doc

    # 6. Unlocked mode: check if prompt requires document search
    if has_doc_indicator or _looks_like_full_doc_request(user_query):
        return "SEARCH_DOCS", None

    # 7. Fallback to direct CHAT (e.g., C++ coding, standard queries)
    return "CHAT", None


def _looks_like_full_doc_request(query: str) -> bool:
    words = set(tokenize_fast(query))
    return bool(words & FULL_DOC_INTENT_WORDS)


def map_reduce_answer(user_query: str, full_text: str) -> str:
    chunks = chunk_text(full_text, chunk_size_words=MAP_CHUNK_WORDS, overlap_words=0)
    total = len(chunks)

    def _map_chunk(item):
        idx, chunk = item
        map_prompt = [
            SystemMessage(content=(
                "Extract facts, key findings, or code snippets relevant to the query from this section. "
                "Be brief and objective. Reply 'NOTHING_RELEVANT' if no match exists."
            )),
            HumanMessage(content=f"QUERY: {user_query}\n\nEXCERPT [{idx}/{total}]:\n{chunk}")
        ]
        try:
            response = plain_llm.invoke(map_prompt)
            note = response.content.strip() if response and response.content else ""
        except Exception:
            note = ""
        if note and "NOTHING_RELEVANT" not in note.upper():
            return f"[Part {idx}/{total}]\n{note}"
        return None

    partial_notes = []
    with ThreadPoolExecutor(max_workers=MAP_REDUCE_MAX_WORKERS) as executor:
        for result in executor.map(_map_chunk, enumerate(chunks, start=1)):
            if result:
                partial_notes.append(result)

    if not partial_notes:
        return "The document was searched in full, but no relevant content matching the request was found."

    combined_notes = "\n\n".join(partial_notes)[:MAX_CONTEXT_CHARS]

    reduce_prompt = [
        SystemMessage(content=(
            "Synthesize the extracted notes into a clear, structured answer. "
            "Rely strictly on the notes provided without introducing external information."
        )),
        HumanMessage(content=f"USER QUERY: {user_query}\n\nEXTRACTED NOTES:\n{combined_notes}")
    ]
    final_response = plain_llm.invoke(reduce_prompt)
    return final_response.content if final_response and final_response.content else "No response generated."


# ==========================================
# 6. DETERMINISTIC EXECUTION STEP
# ==========================================
def run_deterministic_tool_step(user_query: str, chat_history: list = None, active_doc: str = None):
    category, target_file = route_user_query(user_query, active_doc=active_doc)

    # Drop document focus on UNLOCK phrase
    if category == "UNLOCK":
        return None, None, None

    # General chat / coding request skips RAG
    if category == "CHAT":
        return None, None, active_doc

    effective_target = target_file if target_file else active_doc

    if target_file:
        active_doc = target_file

    search_query = condense_query_if_needed(user_query, chat_history, active_doc=effective_target)
    normalized_target = normalize_source(effective_target) if effective_target else None

    # Auto-target single document if present
    if not normalized_target and _looks_like_full_doc_request(user_query):
        only_doc = only_document_in_docs()
        if only_doc:
            normalized_target = normalize_source(only_doc)
            active_doc = only_doc

    # Direct File Reading for full doc inspection or small files
    if normalized_target:
        real_filename = resolve_actual_filename(normalized_target)
        if real_filename:
            content = read_local_file_directly.invoke(real_filename)
            if not is_not_found(content):
                if len(content) > MAX_CONTEXT_CHARS:
                    return "map_reduce_summary", map_reduce_answer(user_query, content), active_doc
                if _looks_like_full_doc_request(user_query):
                    return "read_local_file_directly", content, active_doc

    # Hybrid Search
    result = execute_hybrid_search(search_query, source_filter=normalized_target)

    # Fallback 1: Filter miss -> Try search across all docs
    if is_empty_result(result) and normalized_target:
        result = execute_hybrid_search(search_query, source_filter=None)

    # Fallback 2: Rewritten query miss -> Try raw user query
    if is_empty_result(result) and search_query != user_query:
        result = execute_hybrid_search(user_query, source_filter=normalized_target)

    return "search_knowledge_base", result, active_doc


@tool("read_local_file_directly")
def read_local_file_directly(filename: str) -> str:
    """Reads the full content of a local file by its filename."""
    real_filename = resolve_actual_filename(normalize_source(filename)) or filename
    file_path = os.path.join(DOCS_PATH, real_filename)
    if not os.path.exists(file_path):
        actual_files = os.listdir(DOCS_PATH) if os.path.exists(DOCS_PATH) else []
        return f"File '{filename}' not found. Available files: {', '.join(actual_files)}"

    if real_filename.lower().endswith(".pdf"):
        text = extract_pdf_text(file_path)
        return text if text.strip() else execute_hybrid_search(filename, source_filter=real_filename)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


# ==========================================
# 7. HISTORY CLEANING & GROUNDED PROMPT BUILDER
# ==========================================
def sanitize_chat_history(chat_history: list):
    """
    Strips raw RETRIEVED CONTEXT payloads from previous history turns 
    so old document prompts don't poison general chat mode.
    """
    if not chat_history:
        return []

    cleaned = []
    for msg in chat_history[-4:]:
        content = msg.content
        if "RETRIEVED CONTEXT:" in content and "USER QUESTION:" in content:
            try:
                content = content.split("USER QUESTION:")[1].split("\n\n")[0].strip()
            except Exception:
                pass
        cleaned.append(type(msg)(content=content))
    return cleaned


def build_messages_for_answer(user_query: str, chat_history: list, tool_name: str, tool_result: str):
    clean_history = sanitize_chat_history(chat_history)

    # 1. RAG SUCCESS: Document context retrieved
    if tool_result and not is_empty_result(tool_result):
        safe_context = tool_result[:MAX_CONTEXT_CHARS]

        system_prompt = SystemMessage(content=(
            "You are a precise technical document intelligence assistant.\n"
            "STRICT RULES:\n"
            "1. Base your answer on the provided context below.\n"
            "2. Be concise, direct, and factual. Zero meta-commentary, zero filler phrases.\n"
            "3. If the context contains partial or related info, synthesize what is available. "
            "Only state that information was not found if the context is completely unrelated."
        ))

        payload = HumanMessage(content=(
            f"RETRIEVED CONTEXT:\n```\n{safe_context}\n```\n\n"
            f"USER QUESTION: {user_query}\n\n"
            f"Provide a clear, grounded answer:"
        ))

        return [system_prompt] + clean_history + [payload]

    # 2. RAG MISS: Searched document but found nothing -> Graceful fallback to General Knowledge
    if tool_name and (not tool_result or is_empty_result(tool_result)):
        system_prompt = SystemMessage(content=(
            "You are a helpful local AI workspace assistant. A document search was performed, "
            "but no relevant matches were found in the uploaded files. "
            "Answer the user's question directly using your general knowledge, "
            "and briefly note that this specific detail was not found in the active document."
        ))
        return [system_prompt] + clean_history + [HumanMessage(content=user_query)]

    # 3. PURE CHAT MODE: Bypassed RAG completely (e.g. C++ coding, general talk)
    system_prompt = SystemMessage(content="You are a helpful local AI workspace assistant. Answer directly and concisely.")
    return [system_prompt] + clean_history + [HumanMessage(content=user_query)]