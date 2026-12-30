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

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# Initialize memory
memory = InMemorySaver()

# Compile workflow
graph = builder.compile(
    checkpointer=memory
)

# Create session configuration
def get_config(session_id):

    return {
        "configurable": {
            "thread_id": session_id
        }
    }


# Track available sessions
sessions = set()

# Start application
print("Multi-Session Memory Chatbot")
print("Commands:")
print("/switch - Switch conversation session")
print("/sessions - Display available sessions")
print("exit - Close application")

# Select initial session
session_id = input(
    "\nEnter session ID: "
).strip()

if not session_id:
    session_id = "default"

sessions.add(session_id)

# Conversation loop
while True:

    user_input = input(
        f"\n[{session_id}] You: "
    ).strip()

    if user_input.lower() == "exit":
        break

    if not user_input:
        continue

    # Display available sessions
    if user_input == "/sessions":

        print("Available sessions:")

        for session in sorted(sessions):
            print("-", session)

        continue

    # Switch conversation session
    if user_input == "/switch":

        new_session = input(
            "Enter session ID: "
        ).strip()

        if not new_session:
            print("Session ID cannot be empty.")
            continue

        session_id = new_session

        sessions.add(session_id)

        print("Switched to:", session_id)

        continue

    # Get configuration for active session
    config = get_config(session_id)

    # Execute graph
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

    # Display session information
    print("Session:", session_id)

    print(
        "Messages in memory:",
        len(result["messages"])
    )