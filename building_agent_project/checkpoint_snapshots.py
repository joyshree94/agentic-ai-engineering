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


# Display snapshot details
def display_snapshot(snapshot):

    config = snapshot.config["configurable"]

    checkpoint_id = config.get("checkpoint_id")

    if not checkpoint_id:

        print("No checkpoint available.")

        return

    metadata = snapshot.metadata or {}

    print("\n--- State Snapshot ---")

    print("Thread ID:", config.get("thread_id"))

    print("Checkpoint ID:", checkpoint_id)

    print(
        "Namespace:",
        config.get("checkpoint_ns", "")
    )

    print("Created at:", snapshot.created_at)

    print("Execution source:", metadata.get("source"))

    print("Execution step:", metadata.get("step"))

    print("Next nodes:", snapshot.next)

    # Display previous checkpoint
    if snapshot.parent_config:

        parent_id = snapshot.parent_config[
            "configurable"
        ].get("checkpoint_id")

        print("Parent checkpoint:", parent_id)

    else:

        print("Parent checkpoint: None")

    # Display pending tasks
    print(
        "Tasks:",
        [task.name for task in snapshot.tasks]
    )

    # Display conversation messages
    messages = snapshot.values.get("messages", [])

    print("\n--- Saved Messages ---")

    for index, message in enumerate(
        messages, start=1
    ):

        print(
            f"{index}. {message.type}: "
            f"{message.content}"
        )

    print("Total messages:", len(messages))


# Display checkpoint history
def display_history(graph, config):

    snapshots = list(
        graph.get_state_history(
            config,
            limit=10
        )
    )

    if not snapshots:

        print("No checkpoint history available.")

        return []

    print("\n--- Recent Checkpoint History ---")

    for index, snapshot in enumerate(
        snapshots, start=1
    ):

        checkpoint_id = snapshot.config[
            "configurable"
        ]["checkpoint_id"]

        messages = snapshot.values.get(
            "messages", []
        )

        print(f"\nSnapshot {index}")

        print("Checkpoint ID:", checkpoint_id)

        print("Created at:", snapshot.created_at)

        print(
            "Messages:",
            len(messages)
        )

        print("Next nodes:", snapshot.next)

    return snapshots


# Inspect a selected historical snapshot
def inspect_historical_snapshot(graph, config):

    snapshots = display_history(graph, config)

    if not snapshots:

        return

    try:

        selection = int(
            input("\nSelect snapshot number: ")
        )

        if selection < 1 or selection > len(snapshots):

            print("Invalid snapshot number.")

            return

    except ValueError:

        print("Please enter a valid number.")

        return

    # Retrieve selected checkpoint configuration
    selected_snapshot = snapshots[selection - 1]

    checkpoint_config = selected_snapshot.config

    # Retrieve exact historical state
    historical_state = graph.get_state(
        checkpoint_config
    )

    # Display historical checkpoint
    display_snapshot(historical_state)


# Define SQLite database location
database_path = Path(__file__).with_name(
    "l14_snapshots.sqlite"
)

# Initialize persistent memory
with SqliteSaver.from_conn_string(
    str(database_path)
) as memory:

    # Compile graph
    graph = builder.compile(
        checkpointer=memory
    )

    # Define thread
    config = {
        "configurable": {
            "thread_id": "snapshot_session"
        }
    }

    print("Checkpoint Snapshot Chatbot")

    print("\nAvailable commands:")

    print("/state - Inspect latest state")

    print("/history - Display checkpoint history")

    print("/snapshot - Inspect historical checkpoint")

    print("exit - Close application")

    # Conversation loop
    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        # Inspect latest state
        if user_input == "/state":

            snapshot = graph.get_state(config)

            display_snapshot(snapshot)

            continue

        # Display history
        if user_input == "/history":

            display_history(graph, config)

            continue

        # Inspect historical snapshot
        if user_input == "/snapshot":

            inspect_historical_snapshot(
                graph,
                config
            )

            continue

        # Execute graph
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        print(
            "AI:",
            result["messages"][-1].content
        )

        print(
            "Messages in memory:",
            len(result["messages"])
        )