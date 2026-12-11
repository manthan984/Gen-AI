import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="Dumb Chatbot", page_icon="🤪")
st.title("Dumb Chatbot 🤪")
st.caption("Messages stay on screen, but I still forget everything when answering.")

@st.cache_resource
def get_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_tokens=1000,
        thinking_level="low",
    )

model = get_model()

def stream_text(prompt: str):
    for chunk in model.stream(prompt):
        if isinstance(chunk.content, str):
            yield chunk.content
        elif isinstance(chunk.content, list):
            for block in chunk.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    yield block.get("text", "")

# 1. Create a list in session_state to hold screen history across reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Redraw all previous messages on every rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 3. Handle new input
if user_prompt := st.chat_input("Ask something..."):
    # Show and save user prompt
    with st.chat_message("user"):
        st.markdown(user_prompt)
    st.session_state.messages.append({"role": "user", "content": user_prompt})

    # Stream and save bot reply (st.write_stream returns the full final string)
    with st.chat_message("assistant"):
        full_reply = st.write_stream(stream_text(user_prompt))
    st.session_state.messages.append({"role": "assistant", "content": full_reply})