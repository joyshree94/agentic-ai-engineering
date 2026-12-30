import os
import operator
import argparse

from uuid import uuid4

os.environ.setdefault(
    "LANGGRAPH_STRICT_MSGPACK",
    "true"
)

from typing import Annotated

from typing_extensions import TypedDict, NotRequired

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.checkpoint.sqlite import SqliteSaver


# 1. Define shared graph state
class GraphState(TypedDict):

    topic: str

    draft: NotRequired[str]

    review: NotRequired[str]

    final_report: NotRequired[str]

    history: Annotated[
        list[str],
        operator.add
    ]


# 2. Define draft creation node
def create_draft(state: GraphState):

    print("--- CREATE DRAFT ---")

    draft = (

        f"Learn the core concepts of "

        f"{state['topic']}."

    )


    return {

        "draft": draft,

        "history": [
            "Original draft created"
        ]

    }


# 3. Define review node
def review_draft(state: GraphState):

    print("--- REVIEW DRAFT ---")

    word_count = len(

        state["draft"].split()

    )


    review = f"Draft contains {word_count} words."


    return {

        "review": review,

        "history": [
            "Draft reviewed"
        ]

    }


# 4. Define finalization node
def finalize_report(state: GraphState):

    print("--- FINALIZE REPORT ---")


    report = (

        f"{state['draft']}\n"

        f"Review: {state['review']}"

    )


    return {

        "final_report": report,

        "history": [
            "Report finalized"
        ]

    }


# 5. Create workflow
workflow = StateGraph(GraphState)


# 6. Register nodes
workflow.add_node(

    "create_draft",

    create_draft

)

workflow.add_node(

    "review_draft",

    review_draft

)

workflow.add_node(

    "finalize_report",

    finalize_report

)


# 7. Connect nodes
workflow.add_edge(

    START,

    "create_draft"

)

workflow.add_edge(

    "create_draft",

    "review_draft"

)

workflow.add_edge(

    "review_draft",

    "finalize_report"

)

workflow.add_edge(

    "finalize_report",

    END

)


# 8. Display checkpoint history
def show_checkpoints(app, config):

    checkpoints = list(

        app.get_state_history(config)

    )


    print("\n--- CHECKPOINT HISTORY ---")

    print(

        "Total checkpoints:",

        len(checkpoints)

    )


    for snapshot in checkpoints:

        checkpoint_id = snapshot.config[

            "configurable"

        ].get("checkpoint_id")


        print("\nCheckpoint ID:", checkpoint_id)

        print("Next nodes:", snapshot.next)

        print("State:", snapshot.values)

        print("Metadata:", snapshot.metadata)


    return checkpoints


# 9. Execute application
if __name__ == "__main__":


    # Optional command for inspecting an existing thread
    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--inspect",

        help="Inspect a previously saved thread ID."

    )

    args = parser.parse_args()


    # Create SQLite checkpointer
    with SqliteSaver.from_conn_string(

        "advanced_checkpoints.sqlite"

    ) as checkpointer:


        # Compile graph with checkpointing
        app = workflow.compile(

            checkpointer=checkpointer

        )


        # Inspect a previously saved workflow
        if args.inspect:

            config = {

                "configurable": {

                    "thread_id": args.inspect

                }

            }


            show_checkpoints(app, config)


        else:


            # Create a new thread for this experiment
            thread_id = str(uuid4())


            config = {

                "configurable": {

                    "thread_id": thread_id

                }

            }


            topic = input(

                "Enter learning topic: "

            ).strip()


            if not topic:

                print("Topic cannot be empty.")


            else:


                print("\nThread ID:", thread_id)


                # 10. Run original workflow
                initial_state = {

                    "topic": topic,

                    "history": [
                        "Request received"
                    ]

                }


                original_result = app.invoke(

                    initial_state,

                    config

                )


                print("\n--- ORIGINAL REPORT ---")

                print(

                    original_result["final_report"]

                )


                # Save original final checkpoint configuration
                original_snapshot = app.get_state(config)

                original_config = original_snapshot.config


                # 11. Retrieve checkpoint history
                checkpoints = show_checkpoints(

                    app,

                    config

                )


                # 12. Select checkpoint before review
                selected_checkpoint = next(

                    snapshot

                    for snapshot in checkpoints

                    if snapshot.next == ("review_draft",)

                )


                # 13. Inspect selected checkpoint
                historical_state = app.get_state(

                    selected_checkpoint.config

                )


                print("\n--- SELECTED CHECKPOINT ---")

                print(

                    "Saved state:",

                    historical_state.values

                )

                print(

                    "Next nodes:",

                    historical_state.next

                )


                # 14. Replay original checkpoint
                print("\n--- REPLAYING WORKFLOW ---")


                replay_result = app.invoke(

                    None,

                    selected_checkpoint.config

                )


                print("\nReplay result:")

                print(

                    replay_result["final_report"]

                )


                # 15. Modify saved draft
                revised_draft = input(

                    "\nEnter revised draft: "

                ).strip()


                if not revised_draft:

                    revised_draft = (

                        f"Practice {topic} by building "

                        "a simple workflow."

                    )


                fork_config = app.update_state(

                    selected_checkpoint.config,

                    values={

                        "draft": revised_draft,

                        "history": [
                            "Draft manually revised"
                        ]

                    },

                    as_node="create_draft"

                )


                # 16. Inspect forked state
                fork_snapshot = app.get_state(

                    fork_config

                )


                print("\n--- FORKED STATE ---")

                print(fork_snapshot.values)

                print(

                    "Next nodes:",

                    fork_snapshot.next

                )


                # 17. Execute forked workflow
                print("\n--- EXECUTING FORK ---")


                fork_result = app.invoke(

                    None,

                    fork_config

                )


                print("\n--- ALTERNATIVE REPORT ---")

                print(

                    fork_result["final_report"]

                )


                # 18. Verify original report
                saved_original = app.get_state(

                    original_config

                )


                print("\n--- ORIGINAL REPORT STILL SAVED ---")

                print(

                    saved_original.values["final_report"]

                )


                print("\n--- FORK EXECUTION HISTORY ---")


                for event in fork_result["history"]:

                    print("-", event)


                print("\nSaved thread ID:", thread_id)