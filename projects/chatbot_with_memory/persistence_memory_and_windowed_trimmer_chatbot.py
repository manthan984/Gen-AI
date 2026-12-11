import json
from dotenv import load_dotenv
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
    trim_messages
)

load_dotenv()

HISTORY_FILE = Path("data/persistence_and_windowed_chatbot/chat_history.json")

HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = SystemMessage(
    content="You are a concise and direct AI chat assistant."
)

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    max_tokens = 1000,
    thinking_level="low",
    include_thoughts = False  # Prevents internal Thinking Process text from leaking
)

# 1. Configure the sliding-window trimmer
trimmer = trim_messages(
    max_tokens=2000,          # Max tokens sent to Gemini per turn
    strategy="last",          # Keep the most recent messages
    token_counter=model,      # Uses Gemini's tokenizer to count message tokens
    include_system=True,      # Always keep SYSTEM_PROMPT at index 0
    start_on="human",         # Never start the trimmed slice on an orphaned AI reply
    allow_partial=False,      # Drop whole messages rather than cutting one in half
)

# 2. Disk Perrsistence helper.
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

chat_history = load_history()

print("------------- Welcome to Persistent Memory Chatbot ----------------")
print(f"Loaded {len(chat_history) - 1} past messages from {HISTORY_FILE}")
print("Commands: '0' exit | '/history' full disk | '/trimmed' model window | '/clear' reset")

while True:
    user_input = input("\nUser: ")

    if user_input == "0":
        print("------------------ Closing Chat --------------")
        break
    elif user_input == "/history":
        print(f"\n--- Full Disk History ({len(chat_history)} msgs) ---")
        for msg in chat_history:
            print(f"[{msg.type.upper()}]: {extract_text(msg)}")
        continue
    elif user_input == "/trimmed":
        window = trimmer.invoke(chat_history)
        print(f"\n--- Active Model Window ({len(window)} msgs) ---")
        for msg in window:
            print(f"[{msg.type.upper()}]: {extract_text(msg)}")
        continue
    elif user_input == "/clear":
        chat_history = [SYSTEM_PROMPT]
        save_history(chat_history)
        print("Memory wiped from RAM and disk.")
        continue

    # user gave a prompt -> save it in history
    chat_history.append(HumanMessage(content=user_input))
    save_history(chat_history)

    # Trim before sending it to Model (full chat history still stays intact).
    trimmed_msg = trimmer.invoke(chat_history)

    print("Bot: ", end="", flush=True)
    full_chunk = None

    # get model reply and start showing it to the user.
    for chunk in model.stream(trimmed_msg):
        full_chunk = chunk if full_chunk is None else full_chunk + chunk
        text = extract_text(chunk)

        if text:
            print(text, end='', flush=True)
    print()

    if full_chunk:
        chat_history.append(full_chunk)
        save_history(chat_history)
