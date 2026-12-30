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

    return {
        "messages": [response]
    }


# Create workflow
builder = StateGraph(MessagesState)

builder.add_node(
    "chatbot",
    chatbot
)

builder.add_edge(
    START,
    "chatbot"
)

builder.add_edge(
    "chatbot",
    END
)


# Configure conversation thread
def get_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


# List saved threads
def list_threads(memory):

    thread_ids = set()

    for checkpoint in memory.list(None):

        thread_id = checkpoint.config[
            "configurable"
        ]["thread_id"]

        thread_ids.add(thread_id)

    return sorted(thread_ids)


# Display memory statistics
def show_statistics(
    graph,
    memory,
    thread_id,
    database_path
):

    config = get_config(thread_id)

    state = graph.get_state(config)

    messages = state.values.get(
        "messages", []
    )

    # Count saved checkpoints
    checkpoint_count = sum(
        1 for _ in memory.list(config)
    )

    # Get database file size
    database_size = (
        database_path.stat().st_size
        if database_path.exists()
        else 0
    )

    print("\n--- Memory Statistics ---")

    print("Thread ID:", thread_id)

    print(
        "Current messages:",
        len(messages)
    )

    print(
        "Saved checkpoints:",
        checkpoint_count
    )

    print(
        "Total saved threads:",
        len(list_threads(memory))
    )

    print(
        "Main database file size:",
        database_size,
        "bytes"
    )


# Display recent checkpoints
def show_history(graph, thread_id):

    config = get_config(thread_id)

    snapshots = list(
        graph.get_state_history(
            config,
            limit=5
        )
    )

    if not snapshots:

        print("No checkpoint history available.")

        return

    print("\n--- Recent Checkpoints ---")

    for index, snapshot in enumerate(
        snapshots, start=1
    ):

        print(f"\nCheckpoint {index}")

        print(
            "Checkpoint ID:",
            snapshot.config[
                "configurable"
            ]["checkpoint_id"]
        )

        print(
            "Created at:",
            snapshot.created_at
        )

        print(
            "Messages:",
            len(
                snapshot.values.get(
                    "messages", []
                )
            )
        )

        print(
            "Next nodes:",
            snapshot.next
        )


# Reset current thread
def reset_thread(memory, thread_id):

    confirmation = input(
        f"Reset thread '{thread_id}'? (yes/no): "
    ).strip().lower()

    if confirmation != "yes":

        print("Reset cancelled.")

        return

    memory.delete_thread(thread_id)

    print("Conversation memory reset.")

    print(
        "You can reuse thread:",
        thread_id
    )


# Delete a selected thread
def delete_saved_thread(memory):

    saved_threads = list_threads(memory)

    if not saved_threads:

        print("No saved threads available.")

        return None

    print("Saved threads:", saved_threads)

    target = input(
        "Enter thread ID to delete: "
    ).strip()

    if target not in saved_threads:

        print("Thread not found.")

        return None

    confirmation = input(
        f"Delete all checkpoints for '{target}'? "
        "(yes/no): "
    ).strip().lower()

    if confirmation != "yes":

        print("Deletion cancelled.")

        return None

    # Delete persistent checkpoints
    memory.delete_thread(target)

    print("Thread deleted:", target)

    return target


# Display commands
def show_commands():

    print("\nAvailable commands:")
    print("/threads - List saved threads")
    print("/switch - Switch conversation")
    print("/stats - View memory statistics")
    print("/history - View 5 recent checkpoints")
    print("/reset - Clear current thread")
    print("/delete - Delete a saved thread")
    print("/help - Display commands")
    print("exit - Close application")


# Define database file
database_path = Path(__file__).with_name(
    "l14_memory_management.sqlite"
)

# Initialize persistent memory
with SqliteSaver.from_conn_string(
    str(database_path)
) as memory:

    # Compile graph
    graph = builder.compile(
        checkpointer=memory
    )

    print("Persistent Memory Management Agent")

    show_commands()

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

        # List saved threads
        if user_input == "/threads":

            print(
                "Saved threads:",
                list_threads(memory)
            )

            continue

        # Switch thread
        if user_input == "/switch":

            new_thread = input(
                "Enter thread ID: "
            ).strip()

            if new_thread:

                thread_id = new_thread

                print("Switched to:", thread_id)

            else:

                print("Thread ID cannot be empty.")

            continue

        # Display statistics
        if user_input == "/stats":

            show_statistics(
                graph,
                memory,
                thread_id,
                database_path
            )

            continue

        # Display recent history
        if user_input == "/history":

            show_history(
                graph,
                thread_id
            )

            continue

        # Reset current thread
        if user_input == "/reset":

            reset_thread(
                memory,
                thread_id
            )

            continue

        # Delete selected thread
        if user_input == "/delete":

            deleted_thread = delete_saved_thread(
                memory
            )

            if deleted_thread == thread_id:

                thread_id = "default"

                print(
                    "Active thread changed to:",
                    thread_id
                )

            continue

        # Execute chatbot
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

        print(
            "Messages in memory:",
            len(result["messages"])
        )