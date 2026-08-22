import os
import re
import json
import hashlib
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

# ==========================================
# CONFIGURATION CONSTANTS
# ==========================================
DB_PATH = "./database"
DOCS_PATH = "./docs"
HISTORY_FILE = "./database/chat_history.json"
COLLECTION_NAME = "rag_master_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "llama3.1"

# Ollama silently caps context at 2048 tokens unless told otherwise - this is
# the #1 reason large-document answers get cut off / miss the right section.
# Raise this as high as your VRAM allows. 8B model + 8192 ctx is a safe start
# on most modern GPUs; drop to 4096 if you hit OOM errors.
NUM_CTX = 8192

# Chunking: bigger, overlapping, paragraph-aware chunks retrieve far better
# than tiny fixed-word slices, especially for technical/academic PDFs.
CHUNK_SIZE_WORDS = 220
CHUNK_OVERLAP_WORDS = 50
RETRIEVER_K = 8  # fewer, bigger, more relevant chunks > many tiny ones

LOGO_PATH = "./docs/meta-ai-logo.png" 

st.set_page_config(
    page_title="Local Agentic RAG Workspace",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🤖",
    layout="centered"
)

# ==========================================
# CUSTOM UI HEADER WITH LOGO
# ==========================================
header_col1, header_col2 = st.columns([1, 5], vertical_alignment="center")

with header_col1:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=70)
    else:
        st.markdown("### 🤖")

with header_col2:
    st.title("Local Agentic RAG Workspace")
    st.markdown("Chat naturally with your local files using an autonomous local agent.")

st.divider() # Adds a clean visual separator below the header

# ==========================================
# CHAT HISTORY PERSISTENCE
# ==========================================
def save_history_to_disk(chat_history):
    os.makedirs(DB_PATH, exist_ok=True)
    serializable = []
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            serializable.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            serializable.append({"role": "assistant", "content": msg.content})
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def load_history_from_disk():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                messages = []
                for item in data:
                    if item["role"] == "user":
                        messages.append(HumanMessage(content=item["content"]))
                    elif item["role"] == "assistant":
                        messages.append(AIMessage(content=item["content"]))
                return messages
        except Exception:
            pass
    return [
        AIMessage(content="Hey! I'm your local AI agent. Ask me about your files or tell me to explain something!")
    ]


# ==========================================
# DOCUMENT CHUNKING (paragraph/sentence aware)
# ==========================================
def chunk_text(content: str, chunk_size_words=CHUNK_SIZE_WORDS, overlap_words=CHUNK_OVERLAP_WORDS):
    """
    Splits on paragraph boundaries first (so a chunk doesn't randomly start
    mid-sentence), then packs paragraphs into ~chunk_size_words chunks with
    overlap, falling back to word-slicing only for a single giant paragraph.
    """
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if p.strip()]
    if not paragraphs:
        paragraphs = [content.strip()]

    chunks = []
    current_words = []

    for para in paragraphs:
        para_words = para.split()

        # A single paragraph longer than the chunk size gets sliced on its own.
        if len(para_words) > chunk_size_words:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []
            for i in range(0, len(para_words), chunk_size_words - overlap_words):
                chunks.append(" ".join(para_words[i:i + chunk_size_words]))
            continue

        if len(current_words) + len(para_words) > chunk_size_words:
            chunks.append(" ".join(current_words))
            # keep the tail of the previous chunk for overlap/continuity
            current_words = current_words[-overlap_words:] if overlap_words else []

        current_words.extend(para_words)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def extract_pdf_text(file_path: str) -> str:
    """Extracts text page-by-page, tagging pages so retrieval keeps that
    context. Returns '' if the PDF has no extractable text layer (i.e. it's
    scanned images) - that case needs OCR, which this script doesn't do."""
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    text = ""
    for page_num, page in enumerate(reader.pages, start=1):
        t = page.extract_text()
        if t and t.strip():
            text += f"\n\n[Page {page_num}]\n{t}"
    return text


# ==========================================
# DOC SYNC (embeds new AND changed files)
# ==========================================
def auto_sync_docs(collection, embedding_model_encoder):
    """
    Scans ./docs for .txt/.pdf files and (re)ingests any that are new or
    whose content has changed since it was last indexed, using a content
    hash rather than filename alone - so fixing chunking or editing a file
    actually takes effect instead of silently keeping the stale index.
    """
    if not os.path.exists(DOCS_PATH):
        os.makedirs(DOCS_PATH)
        return

    disk_files = [f for f in os.listdir(DOCS_PATH) if f.endswith((".txt", ".pdf"))]

    existing_data = collection.get(include=["metadatas"])
    indexed_hash_by_source = {}
    if existing_data and existing_data["metadatas"]:
        for meta in existing_data["metadatas"]:
            if meta and "source" in meta:
                indexed_hash_by_source[meta["source"]] = meta.get("content_hash")

    for filename in disk_files:
        file_path = os.path.join(DOCS_PATH, filename)

        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        else:  # .pdf
            try:
                content = extract_pdf_text(file_path)
            except Exception as e:
                st.sidebar.warning(f"Couldn't read {filename}: {e}")
                continue

        if not content.strip():
            st.sidebar.warning(
                f"{filename} has no extractable text - likely a scanned/"
                f"image-only PDF. This app can't index it without OCR."
            )
            continue

        content_hash = hashlib.md5(content.encode()).hexdigest()

        # Already indexed with this exact content -> skip.
        if indexed_hash_by_source.get(filename) == content_hash:
            continue

        # Content is new or changed -> wipe old chunks for this file, re-embed.
        collection.delete(where={"source": filename})

        chunks = chunk_text(content)
        ids = [f"{filename}_chunk_{idx}_{content_hash[:6]}" for idx in range(len(chunks))]
        metadatas = [{"source": filename, "content_hash": content_hash} for _ in chunks]
        embeddings = embedding_model_encoder.encode(chunks).tolist()

        collection.upsert(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)


# ==========================================
# 1. SETUP DATABASE & TOOLS
# ==========================================
@st.cache_resource
def load_rag_components():
    from sentence_transformers import SentenceTransformer

    embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = Chroma(
        persist_directory=DB_PATH,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    auto_sync_docs(vectorstore._collection, encoder)

    return vectorstore


vectorstore = load_rag_components()
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

with st.sidebar:
    st.subheader("🔍 Debug Info")
    abs_docs_path = os.path.abspath(DOCS_PATH)
    st.caption(f"Resolved docs path:\n`{abs_docs_path}`")
    if os.path.exists(abs_docs_path):
        files_here = os.listdir(abs_docs_path)
        st.caption(f"Files found ({len(files_here)}):")
        st.code("\n".join(files_here) if files_here else "(empty folder)")
    else:
        st.error("This path does not exist. Streamlit's working directory "
                  "doesn't match where ./docs actually lives.")

    st.caption(f"Context window: {NUM_CTX} tokens | Retrieval k: {RETRIEVER_K}")

    if st.button("🔄 Force full re-index"):
        try:
            vectorstore._collection.delete(where={"source": {"$ne": "__never__"}})
        except Exception:
            pass
        st.cache_resource.clear()
        st.rerun()


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """
    Search the local vector database for information, file contents, or details regarding any query.
    Always use this tool to fetch actual text from the user's documents.
    """
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant database entries found."

    context_chunks = []
    for d in docs:
        source = d.metadata.get("source", "unknown_file")
        context_chunks.append(f"[Source File: {source}]\n{d.page_content}")

    return "\n\n---\n\n".join(context_chunks)


@tool("read_local_file_directly")
def read_local_file_directly(filename: str) -> str:
    """
    Read the physical text or PDF content directly from the ./docs folder if a specific filename is requested.
    """
    file_path = os.path.join(DOCS_PATH, filename)
    if not os.path.exists(file_path):
        actual_files = os.listdir(DOCS_PATH) if os.path.exists(DOCS_PATH) else []
        return f"File '{filename}' not found. Actual files available in workspace: {', '.join(actual_files)}"

    if filename.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif filename.endswith(".pdf"):
        text = extract_pdf_text(file_path)
        return text if text.strip() else (
            "This PDF has no extractable text layer (likely scanned images). "
            "It can't be read directly without OCR - try asking about it via "
            "the knowledge base search instead, or re-export it with a text layer."
        )
    else:
        return "Unsupported file type for direct reading."


tools = [search_knowledge_base, read_local_file_directly]
tools_by_name = {t.name: t for t in tools}


@st.cache_resource
def load_agent_model():
    """Model with tools bound - used only as a fallback agentic path."""
    llm = ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0, num_ctx=NUM_CTX)
    return llm.bind_tools(tools)


@st.cache_resource
def load_plain_model():
    """Model without tools - used for final answer generation once we already
    have real retrieved context, so it can't 'decide' to skip tool use."""
    return ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0, num_ctx=NUM_CTX)


agent_llm = load_agent_model()
plain_llm = load_plain_model()

# ==========================================
# 2. DETERMINISTIC ROUTING
# ==========================================
# Small local models (8B-class) are unreliable at *deciding* whether to call a
# tool. Rather than trust that judgment, we decide in plain Python whether a
# message needs file/document context, and if so we call the tool ourselves
# BEFORE the model ever generates a user-facing answer.

FILENAME_PATTERN = re.compile(
    r'([a-zA-Z0-9_\-]+\.(?:txt|pdf|md|csv|docx|json))', re.IGNORECASE
)

GREETING_PATTERN = re.compile(
    r'^\s*(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|thanks|thank\s+you|thx|ty|bye|goodbye|see\s+ya|ok|okay|sure|sounds\s+good|alright|cool|nice|awesome|great|got\s+it|understood|perfect|wonderful|right|yep|yeah|yes|no|nope)[\s!.,]*$',
    re.IGNORECASE
)

CASUAL_FILLER_WORDS = {
    "hey", "hi", "hello", "bro", "man", "yo", "sup", "lol", "haha",
    "thanks", "thank", "you", "ty", "bye", "ok", "okay", "cool", "nice",
    "there", "whats", "what's", "up", "good", "morning", "night"
}

INFO_SEEKING_KEYWORDS = {
    "file", "files", "doc", "docs", "document", "content", "contents",
    "explain", "summarize", "summary", "what", "tell", "search", "find",
    "read", "show", "txt", "pdf", "csv", "md", "json", "about", "info",
    "information", "know", "says", "say", "have", "dataset", "data",
    "method", "methodology", "result", "results", "conclusion"
}


def extract_filename(text: str):
    match = FILENAME_PATTERN.search(text)
    if match:
        return match.group(1).strip('.,!?;:"\'')
    return None


def needs_document_lookup(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) < 2:
        return False
    if GREETING_PATTERN.match(stripped):
        return False

    words = re.findall(r"[a-zA-Z']+", stripped.lower())
    has_question_mark = "?" in stripped
    has_info_keyword = any(w in INFO_SEEKING_KEYWORDS for w in words)
    all_filler = words and all(w in CASUAL_FILLER_WORDS for w in words)

    if all_filler and not has_question_mark and not has_info_keyword:
        return False

    return True


def run_deterministic_tool_step(user_query: str):
    """Decides + executes the correct tool call in code, not in the LLM."""
    filename = extract_filename(user_query)

    if filename:
        result = read_local_file_directly.invoke(filename)
        return "read_local_file_directly", result

    if needs_document_lookup(user_query):
        result = search_knowledge_base.invoke(user_query)
        return "search_knowledge_base", result

    return None, None


def generate_grounded_answer(chat_history, tool_name, tool_result):
    last_query = chat_history[-1].content.lower() if chat_history else ""
    is_summary_request = any(
        w in last_query for w in ["summarize", "summary", "explain", "break down", "analyze", "thesis"]
    )

    if tool_name and (not tool_result or "No relevant database entries found" in tool_result):
        return ("I couldn't find anything relevant to that in your documents. "
                "Double-check the file has been indexed (see the sidebar), "
                "or try rephrasing the question.")

    if tool_result:
        if is_summary_request:
            system_prompt = SystemMessage(content=(
                "You are an expert AI research scientist and academic peer reviewer. "
                "Below is retrieved content from the user's documents.\n"
                "CRITICAL INSTRUCTIONS:\n"
                "- Give a precise, technical, well-structured answer grounded strictly in the text below.\n"
                "- If the text includes specific names, numbers, or terms (e.g. a dataset name, "
                "an architecture, a metric), state them exactly as written - do not paraphrase them away.\n"
                "- If the retrieved content doesn't fully answer the question, say what's missing "
                "instead of guessing.\n\n"
                f"=== RETRIEVED CONTENT ===\n{tool_result}\n=== END RETRIEVED CONTENT ==="
            ))
        else:
            system_prompt = SystemMessage(content=(
                "You are a strict, factual local AI assistant. "
                "Base your answer strictly on the retrieved content below. "
                "If it doesn't contain the answer, say so plainly.\n\n"
                f"=== RETRIEVED CONTENT ===\n{tool_result}\n=== END RETRIEVED CONTENT ==="
            ))
    else:
        system_prompt = SystemMessage(content=(
            "You are a friendly local assistant. This message does not require "
            "looking up any files. Keep your reply brief and natural."
        ))

    messages = [system_prompt] + chat_history
    response = plain_llm.invoke(messages)

    if not response or not response.content:
        return "The model didn't return a valid response. Please try again."

    return response.content


def run_agentic_fallback(chat_history):
    """
    Optional secondary path: lets the model itself decide to call tools.
    Uses proper ToolMessage objects (with tool_call_id), which Ollama's
    tool-calling chat template requires.
    """
    system_prompt = SystemMessage(content=(
        "You are a strict, factual local AI assistant. "
        "CRITICAL RULE: Never invent, guess, or hallucinate file names or file contents. "
        "Always use a tool to fetch real content before answering questions about files."
    ))
    messages = [system_prompt] + chat_history
    response = agent_llm.invoke(messages)

    if not response.tool_calls:
        return response.content

    augmented_messages = messages + [response]
    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        if tool_name in tools_by_name:
            tool_result = tools_by_name[tool_name].invoke(tool_args)
        else:
            tool_result = f"Unknown tool requested: {tool_name}"

        augmented_messages.append(
            ToolMessage(content=str(tool_result), tool_call_id=tool_id)
        )

    final_response = agent_llm.invoke(augmented_messages)
    return final_response.content


# ==========================================
# 3. STREAMLIT CHAT INTERFACE & STATE
# ==========================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_history_from_disk()

for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

user_query = st.chat_input("Type naturally here...")

if user_query:
    st.session_state.chat_history.append(HumanMessage(content=user_query))
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Agent is inspecting files..."):

            tool_name, tool_result = run_deterministic_tool_step(user_query)

            if tool_name:
                st.caption(f"🔧 Tool used: `{tool_name}`")
                with st.expander("Raw tool output (ground truth)"):
                    st.text(tool_result)
                final_answer = generate_grounded_answer(
                    st.session_state.chat_history, tool_name, tool_result
                )
            else:
                final_answer = generate_grounded_answer(
                    st.session_state.chat_history, None, None
                )

            st.markdown(final_answer)
            st.session_state.chat_history.append(AIMessage(content=final_answer))
            save_history_to_disk(st.session_state.chat_history)