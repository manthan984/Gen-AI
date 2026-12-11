from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    max_tokens = 1000,
    thinking_level="low"
)

chat_history = [
    SystemMessage(content="You are a concise and direct AI assistant.")
]

print("------------- Welcome to Memory Chatbot ----------------")
print("####### Enter '0' to exit | '/history' to inspect #########")

def extract_text(chunk) -> str:
    if isinstance(chunk.content, str):
        return chunk.content

    if isinstance(chunk.content, list):
        return "".join(
            block.get("text", "")
            for block in chunk.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""

while True:
    user_input = input("\nUser: ")
    if user_input == "0":
        print("------------------ Closing Chat --------------")
        break
    elif user_input == "/history":
        for msg in chat_history:
            print(f"[{msg.type.upper()}]: {msg.content}")
        continue

    chat_history.append(HumanMessage(content=user_input))

    print("Bot: ", end='', flush=True)
    full_chunk = None

    for chunk in model.stream(chat_history):
        full_chunk = chunk if full_chunk is None else full_chunk + chunk

        text = extract_text(chunk)
        if text:
            print(text, end='', flush=True)
    print()

    if full_chunk:
        chat_history.append(full_chunk)