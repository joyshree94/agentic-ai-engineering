from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)

# Define chatbot node
def chatbot(state: MessagesState):

    response = llm.invoke(state["messages"])

    return {"messages": [response]}


# Create workflow
builder = StateGraph(MessagesState)

# Add node
builder.add_node("chatbot", chatbot)

# Add edges
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# Initialize ephemeral memory
memory = InMemorySaver()

# Compile graph with memory
graph = builder.compile(
    checkpointer=memory
)

# Define conversation thread
config = {
    "configurable": {
        "thread_id": "session_1"
    }
}

# Start chatbot
print("Ephemeral Memory Chatbot")
print("Session ID: session_1")
print("Type 'exit' to quit.")

while True:

    user_input = input("\nYou: ")

    if user_input.lower().strip() == "exit":
        break

    if not user_input.strip():
        continue

    # Execute graph with only the new message
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config
    )

    # Display AI response
    print("AI:", result["messages"][-1].content)

    # Display total messages in memory
    print(
        "Messages in memory:",
        len(result["messages"])
    )