import json
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
    trim_messages,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError

load_dotenv()

st.set_page_config(page_title="Persistent Memory Chatbot", page_icon="🧠")
st.title("Persistent Memory Chatbot 🧠")

# Anchor to gen_AI root so data/ resolves consistently regardless of working directory
ROOT_DIR = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
HISTORY_FILE = ROOT_DIR / "data" / "persistence_and_windowed_chatbot" / "chat_history.json"
HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = SystemMessage(
    content="You are a concise and direct AI chat assistant."
)

@st.cache_resource
def get_model_and_trimmer():
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_tokens=1000,
        thinking_level="low",
        include_thoughts=False,
    )
    trimmer = trim_messages(
        max_tokens=2000,
        strategy="last",
        token_counter=model,
        include_system=True,
        start_on="human",
        allow_partial=False,
    )
    return model, trimmer

model, trimmer = get_model_and_trimmer()

# Disk persistence helpers
def load_history() -> list:
    if HISTORY_FILE.exists():
        raw_data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return messages_from_dict(raw_data)
    return [SYSTEM_PROMPT]

def save_history(messages: list) -> None:
    serialized = messages_to_dict(messages)
    HISTORY_FILE.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

def extract_text(msg) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return "".join(
            block.get("text", "")
            for block in msg.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""

# 1. Load persisted history from disk into session_state on first load
if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_history()

# 2. Sidebar controls (replaces /clear, /history, and /trimmed commands)
with st.sidebar:
    st.subheader("Memory Controls")
    st.caption(f"Storage: `{HISTORY_FILE.relative_to(ROOT_DIR)}`")

    if st.button("Clear Memory (RAM & Disk) 🗑️", use_container_width=True):
        st.session_state.chat_history = [SYSTEM_PROMPT]
        save_history(st.session_state.chat_history)
        st.rerun()

    trimmed_window = trimmer.invoke(st.session_state.chat_history)
    col1, col2 = st.columns(2)
    col1.metric("Disk Msgs", len(st.session_state.chat_history) - 1)
    col2.metric("Window Msgs", len(trimmed_window) - 1)

    with st.expander("Active Model Window (/trimmed)"):
        for msg in trimmed_window:
            st.markdown(f"**[{msg.type.upper()}]:** {extract_text(msg)}")

    with st.expander("Full Disk History (/history)"):
        for msg in st.session_state.chat_history:
            st.markdown(f"**[{msg.type.upper()}]:** {extract_text(msg)}")

# 3. Render full persisted conversation on screen
for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(extract_text(msg))
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(extract_text(msg))

# 4. Handle new user input
if user_input := st.chat_input("Ask something..."):
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    trimmed_msg = trimmer.invoke(st.session_state.chat_history)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_chunk = None
        streamed_text = ""

        try:
            for chunk in model.stream(trimmed_msg):
                full_chunk = chunk if full_chunk is None else full_chunk + chunk
                text = extract_text(chunk)
                if text:
                    streamed_text += text
                    placeholder.markdown(streamed_text + "▌")

            placeholder.markdown(streamed_text)

            # Save both turns to disk only after the stream completes cleanly
            if full_chunk:
                st.session_state.chat_history.append(full_chunk)
                save_history(st.session_state.chat_history)
                st.rerun()  # Refresh sidebar metrics and window preview

        except GoogleAPIError as e:
            st.session_state.chat_history.pop()
            st.error(f"API Error: {e.message if hasattr(e, 'message') else e}")