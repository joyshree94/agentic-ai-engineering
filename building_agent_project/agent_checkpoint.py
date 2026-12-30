import os
import argparse

from contextlib import nullcontext

from dotenv import load_dotenv

from typing_extensions import NotRequired

from langchain_openai import ChatOpenAI

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.checkpoint.memory import InMemorySaver


# 1. Load environment variables
load_dotenv()

# Enable strict checkpoint deserialization
os.environ.setdefault(
    "LANGGRAPH_STRICT_MSGPACK",
    "true"
)


# 2. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)


# 3. Define system instructions
SYSTEM_INSTRUCTION = (
    "You are a helpful Agentic AI teacher. "
    "Remember previous conversation details "
    "and provide clear educational explanations."
)


# 4. Define custom agent state
class AgentState(MessagesState):

    turn_count: NotRequired[int]


# 5. Define assistant node
def assistant_node(state: AgentState):

    messages = [

        SystemMessage(
            content=SYSTEM_INSTRUCTION
        ),

        *state["messages"]

    ]

    response = llm.invoke(messages)

    return {

        "messages": [response],

        "turn_count": (
            state.get("turn_count", 0) + 1
        )

    }


# 6. Create workflow
workflow = StateGraph(AgentState)


# 7. Register nodes
workflow.add_node(
    "assistant",
    assistant_node
)


# 8. Connect nodes
workflow.add_edge(
    START,
    "assistant"
)

workflow.add_edge(
    "assistant",
    END
)


# 9. Create checkpointer
def create_checkpointer(storage):

    if storage == "sqlite":

        from langgraph.checkpoint.sqlite import SqliteSaver

        return SqliteSaver.from_conn_string(
            "agent_checkpoints.sqlite"
        )

    return nullcontext(
        InMemorySaver()
    )


# 10. Create thread configuration
def create_config(thread_id):

    return {

        "configurable": {

            "thread_id": thread_id

        }

    }


# 11. Display saved conversation history
def display_history(app, config):

    snapshot = app.get_state(config)

    messages = snapshot.values.get(
        "messages",
        []
    )

    print("\n--- SAVED CONVERSATION ---")

    if not messages:

        print("No messages saved.")

    for message in messages:

        print(
            f"{message.type}: {message.content}"
        )

    print(
        "\nCompleted turns:",
        snapshot.values.get("turn_count", 0)
    )

    print(
        "Saved messages:",
        len(messages)
    )


# 12. Display saved checkpoints
def display_checkpoints(app, config):

    checkpoints = list(
        app.get_state_history(config)
    )

    print("\n--- CHECKPOINT HISTORY ---")

    print(
        "Total checkpoints:",
        len(checkpoints)
    )

    # Display the five latest checkpoints
    for snapshot in checkpoints[:5]:

        print(
            "Checkpoint ID:",
            snapshot.config["configurable"].get(
                "checkpoint_id"
            )
        )

        print(
            "Next nodes:",
            snapshot.next
        )

        print("--------------------")


# 13. Execute application
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--storage",

        choices=["memory", "sqlite"],

        default="memory"

    )

    args = parser.parse_args()


    thread_id = input(
        "Enter conversation thread ID: "
    ).strip() or "default"


    # Keep checkpointer open during execution
    with create_checkpointer(args.storage) as checkpointer:


        # Compile graph with checkpointing
        app = workflow.compile(

            checkpointer=checkpointer

        )


        config = create_config(thread_id)


        print("\nPersistent chatbot is ready.")

        print("Storage:", args.storage)

        print("Thread:", thread_id)

        print("Type 'history' to view messages.")

        print("Type 'checkpoints' to inspect checkpoints.")

        print("Type 'switch <thread_id>' to switch threads.")

        print("Type 'exit' to quit.")


        while True:

            user_input = input("\nYou: ").strip()


            if user_input.lower() == "exit":

                print("Goodbye!")

                break


            if user_input.lower() == "history":

                display_history(app, config)

                continue


            if user_input.lower() == "checkpoints":

                display_checkpoints(app, config)

                continue


            if user_input.lower().startswith("switch "):

                new_thread = user_input[7:].strip()

                if new_thread:

                    thread_id = new_thread

                    config = create_config(thread_id)

                    print(
                        "Switched to thread:",
                        thread_id
                    )

                continue


            if not user_input:

                print("Please enter a message.")

                continue


            # Only pass the new user message
            result = app.invoke(

                {

                    "messages": [
                        HumanMessage(
                            content=user_input
                        )
                    ]

                },

                config=config

            )


            print(
                "AI:",
                result["messages"][-1].content
            )


            print(
                "Completed turns:",
                result["turn_count"]
            )