import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="Memory Chatbot", page_icon="🧠")
st.title("Memory Chatbot 🧠")

@st.cache_resource
def get_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_tokens=1000,
        thinking_level="low",
    )

model = get_model()

# Works on both streaming chunks and saved AIMessage/AIMessageChunk objects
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

# 1. Initialize typed message history in session_state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content="You are a concise and direct AI assistant.")
    ]

# Sidebar controls (replaces /history and reset)
with st.sidebar:
    if st.button("Clear Memory 🗑️"):
        st.session_state.chat_history = [
            SystemMessage(content="You are a concise and direct AI assistant.")
        ]
        st.rerun()

    with st.expander("Inspect Raw History"):
        for msg in st.session_state.chat_history:
            st.text(f"[{msg.type.upper()}]: {msg.content}")

# 2. Render previous turns from BaseMessage objects
for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(extract_text(msg))
    elif isinstance(msg, AIMessage):  # Also matches AIMessageChunk (its subclass)
        with st.chat_message("assistant"):
            st.markdown(extract_text(msg))

# 3. Handle new user input
if user_input := st.chat_input("Ask something..."):
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_chunk = None
        streamed_text = ""

        # Accumulate full_chunk to preserve Gemini thought signatures
        for chunk in model.stream(st.session_state.chat_history):
            full_chunk = chunk if full_chunk is None else full_chunk + chunk
            text = extract_text(chunk)
            if text:
                streamed_text += text
                placeholder.markdown(streamed_text + "▌")

        placeholder.markdown(streamed_text)

    if full_chunk:
        st.session_state.chat_history.append(full_chunk)