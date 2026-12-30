from pathlib import Path
from dotenv import load_dotenv
from typing_extensions import NotRequired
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
    temperature=0.7
)

# Define custom state
class AgentState(MessagesState):

    prepared_question: NotRequired[str]


# Node 1: Prepare user request
def prepare_request(state: AgentState):

    question = state["messages"][-1].content

    print("\n[Node] Preparing request...")

    return {
        "prepared_question": question
    }


# Node 2: Generate AI response
def chatbot(state: AgentState):

    print("[Node] Executing chatbot...")

    print(
        "[Question]",
        state["prepared_question"]
    )

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


# Create workflow
builder = StateGraph(AgentState)

builder.add_node(
    "prepare_request",
    prepare_request
)

builder.add_node(
    "chatbot",
    chatbot
)

builder.add_edge(
    START,
    "prepare_request"
)

builder.add_edge(
    "prepare_request",
    "chatbot"
)

builder.add_edge(
    "chatbot",
    END
)


# Display checkpoint history
def show_history(graph, config):

    snapshots = list(
        graph.get_state_history(
            config,
            limit=20
        )
    )

    if not snapshots:

        print("No checkpoint history available.")

        return

    print("\n--- Checkpoint History ---")

    for index, snapshot in enumerate(
        snapshots, start=1
    ):

        checkpoint_id = snapshot.config[
            "configurable"
        ]["checkpoint_id"]

        print(f"\nCheckpoint {index}")

        print("Checkpoint ID:", checkpoint_id)

        print("Next nodes:", snapshot.next)

        print(
            "Prepared question:",
            snapshot.values.get(
                "prepared_question",
                "Not prepared yet"
            )
        )


# Replay a historical checkpoint
def replay_checkpoint(graph, config):

    # Retrieve saved checkpoints
    history = list(
        graph.get_state_history(config)
    )

    # Select checkpoints before chatbot execution
    replay_points = [
        snapshot
        for snapshot in history
        if snapshot.next == ("chatbot",)
    ]

    if not replay_points:

        print("No suitable replay points found.")

        return

    print("\n--- Available Replay Points ---")

    for index, snapshot in enumerate(
        replay_points, start=1
    ):

        print(
            f"{index}.",
            snapshot.values.get(
                "prepared_question"
            )
        )

        print(
            "Checkpoint ID:",
            snapshot.config[
                "configurable"
            ]["checkpoint_id"]
        )

    # Select checkpoint
    try:

        selection = int(
            input("\nSelect replay point: ")
        )

        if selection < 1 or selection > len(replay_points):

            print("Invalid replay point.")

            return

    except ValueError:

        print("Please enter a valid number.")

        return

    # Retrieve selected checkpoint
    selected_snapshot = replay_points[
        selection - 1
    ]

    print(
        "Replaying an older checkpoint creates "
        "a new execution path."
    )

    confirmation = input(
        "Continue replay? (yes/no): "
    ).strip().lower()

    if confirmation != "yes":

        print("Replay cancelled.")

        return

    print("\n--- Replaying Workflow ---")

    # Resume execution from selected checkpoint
    result = graph.invoke(
        None,
        selected_snapshot.config
    )

    # Display replayed response
    print(
        "Replayed AI response:",
        result["messages"][-1].content
    )

    print(
        "Messages in replayed state:",
        len(result["messages"])
    )


# Define SQLite database
database_path = Path(__file__).with_name(
    "l14_time_travel.sqlite"
)

# Initialize persistent memory
with SqliteSaver.from_conn_string(
    str(database_path)
) as memory:

    # Compile workflow
    graph = builder.compile(
        checkpointer=memory
    )

    # Configure thread
    config = {
        "configurable": {
            "thread_id": "time_travel_session"
        }
    }

    print("LangGraph Time Travel Chatbot")

    print("\nAvailable commands:")
    print("/history - Display checkpoints")
    print("/replay - Replay a previous checkpoint")
    print("/state - Inspect current conversation")
    print("exit - Close application")

    # Conversation loop
    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        # Inspect checkpoint history
        if user_input == "/history":

            show_history(graph, config)

            continue

        # Replay previous checkpoint
        if user_input == "/replay":

            replay_checkpoint(graph, config)

            continue

        # Inspect current conversation
        if user_input == "/state":

            state = graph.get_state(config)

            messages = state.values.get(
                "messages", []
            )

            print("\n--- Current Conversation ---")

            for message in messages:

                print(
                    f"{message.type}: "
                    f"{message.content}"
                )

            print(
                "Total messages:",
                len(messages)
            )

            continue

        # Execute normal conversation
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