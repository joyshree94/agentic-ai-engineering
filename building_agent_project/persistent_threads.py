from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)
from langgraph.checkpoint.sqlite import SqliteSaver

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

# Create session configuration
def get_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# Retrieve saved conversation threads
def list_threads(memory):

    thread_ids = set()

    for checkpoint in memory.list(None):

        thread_id = checkpoint.config[
            "configurable"
        ]["thread_id"]

        thread_ids.add(thread_id)

    return sorted(thread_ids)


# Display available commands
def show_commands():

    print("\nAvailable commands:")

    print("/threads - List saved threads")

    print("/switch - Switch conversation")

    print("/current - Display current thread")

    print("/help - Display commands")

    print("exit - Close application")


# Define database location
database_path = Path(__file__).with_name(
    "l14_threads.sqlite"
)

# Initialize persistent memory
with SqliteSaver.from_conn_string(
    str(database_path)
) as memory:

    # Compile graph
    graph = builder.compile(
        checkpointer=memory
    )

    print("Persistent Multi-Thread Chatbot")

    show_commands()

    # Display previously saved threads
    saved_threads = list_threads(memory)

    print("\nSaved threads:", saved_threads)

    # Select initial thread
    thread_id = input(
        "\nEnter thread ID: "
    ).strip()

    if not thread_id:

        thread_id = "default"

    # Conversation loop
    while True:

        user_input = input(
            f"\n[{thread_id}] You: "
        ).strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        # Display commands
        if user_input == "/help":

            show_commands()

            continue

        # List saved conversation threads
        if user_input == "/threads":

            saved_threads = list_threads(memory)

            print("Saved threads:")

            for session in saved_threads:

                print("-", session)

            continue

        # Display current thread
        if user_input == "/current":

            config = get_config(thread_id)

            state = graph.get_state(config)

            messages = state.values.get(
                "messages", []
            )

            print("Current thread:", thread_id)

            print(
                "Stored messages:",
                len(messages)
            )

            continue

        # Switch conversation
        if user_input == "/switch":

            new_thread = input(
                "Enter thread ID: "
            ).strip()

            if not new_thread:

                print("Thread ID cannot be empty.")

                continue

            thread_id = new_thread

            print("Switched to:", thread_id)

            continue

        # Execute graph
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=get_config(thread_id)
        )

        print(
            "AI:",
            result["messages"][-1].content
        )

        print("Thread:", thread_id)

        print(
            "Messages in memory:",
            len(result["messages"])
        )

print("\nAll saved conversations remain in SQLite.")