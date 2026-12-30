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

# Compile graph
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


# Inspect current conversation memory
def inspect_memory(config):

    state = graph.get_state(config)

    messages = state.values.get("messages", [])

    if not messages:
        print("Memory is empty.")
        return

    print("\n--- Conversation Memory ---")

    for index, message in enumerate(messages, start=1):

        print(
            f"{index}. {message.type}: "
            f"{message.content}"
        )

    print("Total messages:", len(messages))


# Inspect saved checkpoints
def inspect_checkpoints(config):

    checkpoints = list(
        graph.get_state_history(config)
    )

    if not checkpoints:
        print("No checkpoints available.")
        return

    print("\n--- Checkpoint History ---")

    for index, checkpoint in enumerate(
        checkpoints, start=1
    ):

        messages = checkpoint.values.get(
            "messages", []
        )

        print(f"\nCheckpoint {index}")

        print(
            "Saved messages:",
            len(messages)
        )

        print("Next nodes:", checkpoint.next)

    print(
        "\nTotal checkpoints:",
        len(checkpoints)
    )


# Reset conversation memory
def reset_memory(session_id):

    memory.delete_thread(session_id)

    print("Memory successfully cleared.")

    print("Session:", session_id)


# Start application
print("Memory Management Chatbot")

print("\nAvailable commands:")
print("/memory - Inspect conversation memory")
print("/checkpoints - Inspect state checkpoints")
print("/reset - Clear conversation memory")
print("/switch - Switch session")
print("exit - Close application")

# Select initial session
session_id = "session_1"

# Conversation loop
while True:

    user_input = input(
        f"\n[{session_id}] You: "
    ).strip()

    if user_input.lower() == "exit":
        break

    if not user_input:
        continue

    config = get_config(session_id)

    # Inspect conversation history
    if user_input == "/memory":

        inspect_memory(config)

        continue

    # Inspect checkpoint history
    if user_input == "/checkpoints":

        inspect_checkpoints(config)

        continue

    # Reset active conversation
    if user_input == "/reset":

        confirmation = input(
            "Delete this session's memory? (yes/no): "
        ).strip().lower()

        if confirmation == "yes":

            reset_memory(session_id)

        else:

            print("Reset cancelled.")

        continue

    # Switch session
    if user_input == "/switch":

        new_session = input(
            "Enter session ID: "
        ).strip()

        if new_session:

            session_id = new_session

            print("Switched to:", session_id)

        else:

            print("Session ID cannot be empty.")

        continue

    # Execute chatbot
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config
    )

    print("AI:", result["messages"][-1].content)

    print(
        "Messages in memory:",
        len(result["messages"])
    )