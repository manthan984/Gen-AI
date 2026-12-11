from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    max_tokens = 1000,
    thinking_level="low"
)

print("------------- Welcome to dumb chatbot ----------------")
print("I can't remember anything 🤪")
print("####### Enter '0' for exiting the chat #########")

while True:
    response = input("User: ")
    if response == '0':
        print("------------------ Closing chat -----------------")
        break

    print("Bot: ", end="", flush=True)

    for chunk in model.stream(response):
        if chunk.content:
            print(chunk.content[0]["text"], end="", flush=True)
    print()
