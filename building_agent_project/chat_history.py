from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables
load_dotenv()

# Initialize the language model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Initialize chat history
chat_history = [
    SystemMessage(content="You are a helpful assistant.")
]

# Start conversation loop
while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # Store user message
    chat_history.append(
        HumanMessage(content=user_input)
    )

    # Send entire message history to the model
    response = llm.invoke(chat_history)

    # Store AI response
    chat_history.append(response)

    # Display AI response
    print("AI:", response.content)