import os
import json
import streamlit as st
from sentence_transformers import SentenceTransformer
from langchain_core.messages import HumanMessage, AIMessage

from config import DB_PATH, DOCS_PATH, HISTORY_FILE, EMBEDDING_MODEL_NAME, NUM_CTX, LOGO_PATH
from rag_engine import (
    vectorstore,
    auto_sync_docs,
    run_deterministic_tool_step,
    build_messages_for_answer,
    plain_llm,
    clear_database,
)

# ==========================================
# BACKEND INITIALIZATION
# ==========================================
@st.cache_resource
def initialize_backend():
    encoder = SentenceTransformer(EMBEDDING_MODEL_NAME, trust_remote_code=True)
    auto_sync_docs(vectorstore._collection, encoder)


initialize_backend()

# ==========================================
# STREAMLIT UI SETUP
# ==========================================
st.set_page_config(
    page_title="Local Agent Workspace",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "⚡",
    layout="centered"
)

st.markdown("""
    <style>
        .stChatMessage {
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 10px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        .stChatInputContainer { padding-bottom: 20px; }
        .tool-pill {
            display: inline-block;
            padding: 3px 12px;
            border-radius: 999px;
            background: #eef2ff;
            color: #4338ca;
            font-size: 0.75rem;
            font-weight: 600;
            margin-bottom: 8px;
            letter-spacing: 0.02em;
        }
        .doc-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            padding: 4px 0;
            border-bottom: 1px solid rgba(128,128,128,0.15);
        }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================
header_col1, header_col2 = st.columns([1, 6], vertical_alignment="center")

with header_col1:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=60)
    else:
        st.markdown("### ⚡")

with header_col2:
    st.title("Local Agentic Workspace")
    st.caption("High-Precision Intelligence for Text & Code Context")

st.divider()

# ==========================================
# PERSISTENCE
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
        AIMessage(content="Ready. Ask questions across your documents or request code analysis.")
    ]


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.subheader("📂 Workspace Files")

    uploaded_file = st.file_uploader("Upload PDF, TXT, Code, MD", type=["pdf", "txt", "md", "py", "json", "csv"])
    if uploaded_file is not None:
        os.makedirs(DOCS_PATH, exist_ok=True)
        file_path = os.path.join(DOCS_PATH, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded {uploaded_file.name}!")
        st.cache_resource.clear()
        st.rerun()

    if os.path.exists(DOCS_PATH):
        files_here = os.listdir(DOCS_PATH)
        if files_here:
            st.markdown("**Indexed Files:**")
            for f in files_here:
                size = format_size(os.path.getsize(os.path.join(DOCS_PATH, f)))
                st.markdown(
                    f'<div class="doc-row"><span>📄 {f}</span><span>{size}</span></div>',
                    unsafe_allow_html=True
                )
        else:
            st.caption("No files in `./docs` directory.")

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        st.session_state.chat_history = [
            AIMessage(content="Chat history cleared.")
        ]
        st.session_state.active_doc = None
        st.rerun()

    if st.button("🔄 Re-index Workspace", use_container_width=True):
        clear_database()
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.caption(f"⚙️ Embedding: `{EMBEDDING_MODEL_NAME}`\nContext: `{NUM_CTX}` tokens")

# ==========================================
# MAIN INTERFACE & RESPONSE STREAMING
# ==========================================
# 1. Initialize Active Document State
if "active_doc" not in st.session_state:
    st.session_state.active_doc = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_history_from_disk()

# 2. Render Active Document Focus Badge
if st.session_state.active_doc:
    col_lock1, col_lock2 = st.columns([5, 1], vertical_alignment="center")
    with col_lock1:
        st.info(f"🎯 **Locked Document Focus:** `{st.session_state.active_doc}`")
    with col_lock2:
        if st.button("Unlock All", key="unlock_doc"):
            st.session_state.active_doc = None
            st.rerun()

for message in st.session_state.chat_history:
    with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
        st.markdown(message.content)

user_query = st.chat_input("Ask a question about your files or code...")

TOOL_LABELS = {
    "search_knowledge_base": "🔎 Searched workspace",
    "read_local_file_directly": "📄 Read file directly",
    "map_reduce_summary": "📚 Read full file (large context)",
}

if user_query:
    st.session_state.chat_history.append(HumanMessage(content=user_query))
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing context..."):
            # Fixed: Using user_query and chat_history correctly
            tool_name, tool_result, updated_active_doc = run_deterministic_tool_step(
                user_query=user_query, 
                chat_history=st.session_state.chat_history[:-1], 
                active_doc=st.session_state.active_doc
            )
            # Update session state with active document
            st.session_state.active_doc = updated_active_doc

        if tool_name:
            label = TOOL_LABELS.get(tool_name, tool_name)
            st.markdown(f'<span class="tool-pill">{label}</span>', unsafe_allow_html=True)
            if tool_name != "map_reduce_summary":
                with st.expander("Retrieved Document Context"):
                    st.text(tool_result)

        response_container = st.empty()

        if tool_name == "map_reduce_summary":
            full_response = tool_result
            response_container.markdown(full_response)
        else:
            messages = build_messages_for_answer(
                user_query, st.session_state.chat_history[:-1], tool_name, tool_result
            )

            if messages is None:
                full_response = (
                    "The workspace files do not contain relevant information to answer this query. "
                    "Please make sure the file is uploaded or rephrase your question."
                )
                response_container.markdown(full_response)
            else:
                full_response = ""
                try:
                    for chunk in plain_llm.stream(messages):
                        if chunk.content:
                            full_response += chunk.content
                            response_container.markdown(full_response + "▌")
                    response_container.markdown(full_response)
                except Exception as e:
                    full_response = f"Error generating response: {e}"
                    response_container.markdown(full_response)

        st.session_state.chat_history.append(AIMessage(content=full_response))
        save_history_to_disk(st.session_state.chat_history)
        
        # Trigger UI refresh to update state and active document badge
        st.rerun()