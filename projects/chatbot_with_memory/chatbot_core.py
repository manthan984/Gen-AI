from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    max_tokens = 1000,
    thinking_level="low"
)

print("------------- Welcome to dumb chatbot ----------------")
print("Now I can remember things 🧠🤓")
print("####### Enter '0' for exiting the chat #########")

message = [
    {"role" : "system", "content" : "You are a helpful and concise chat assistant."}
]

while True:
    prompt = input("User: ")
    if prompt == '0':
        print("------------------ Closing chat -----------------")
        break

    message.append({"role" : "user", "content" : prompt})
    print("Bot: ", end="", flush=True)
    full_response = ""

    for chunk in model.stream(message):
        if chunk.content:
            print(chunk.content[0]["text"], end="", flush=True)
            full_response += chunk.content[0]["text"]
    print()

    message.append({"role" : "assistant", "content" : full_response})