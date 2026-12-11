import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="Memory Chatbot", page_icon="🧠")
st.title("Memory Chatbot 🧠")
st.caption("Stateful mode: I remember our full conversation.")

@st.cache_resource
def get_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_tokens=1000,
        thinking_level="low",
    )

model = get_model()

def stream_text(messages: list[dict]):
    for chunk in model.stream(messages):
        if isinstance(chunk.content, str):
            yield chunk.content
        elif isinstance(chunk.content, list):
            for block in chunk.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    yield block.get("text", "")

# 1. Initialize chat_history in session_state with the system prompt
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful and concise assistant."}
    ]

# Sidebar button to wipe memory without refreshing the browser
with st.sidebar:
    if st.button("Clear Memory 🗑️"):
        st.session_state.messages = [
            {"role": "system", "content": "You are a helpful and concise assistant."}
        ]
        st.rerun()

# 2. Render all past messages (skip the hidden system prompt)
for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# 3. Handle new user turn
if user_prompt := st.chat_input("Ask something..."):
    # Append user message BEFORE calling the model
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Send the ENTIRE message history list to Gemini
    with st.chat_message("assistant"):
        full_reply = st.write_stream(stream_text(st.session_state.messages))

    # Append assistant reply AFTER streaming finishes
    st.session_state.messages.append({"role": "assistant", "content": full_reply})