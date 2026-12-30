import argparse
from uuid import uuid4
from typing import Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.sqlite import SqliteSaver


# 1. Define structured state
class ReviewState(TypedDict):
    topic: str
    draft: str
    decision: str
    final_output: str
    status: str
    validation_message: str


# 2. Draft generation node
def create_draft(state: ReviewState):

    topic = state["topic"]

    draft = (
        f"Study Plan: {topic}\n"
        "1. Learn the fundamentals.\n"
        "2. Practice with small examples.\n"
        "3. Build a practical project."
    )

    return {
        "draft": draft,
        "status": "awaiting_review"
    }


# 3. Human review node
def review_node(
    state: ReviewState
) -> Command[
    Literal["finalize_node", "reject_node", "review_node"]
]:

    human_response = interrupt({
        "question": "Do you approve this study plan?",
        "draft": state["draft"],
        "options": ["approve", "edit", "reject"],
        "message": state["validation_message"]
    })

    # Validate the response
    if not isinstance(human_response, dict):
        return Command(
            update={
                "validation_message": "Invalid response."
            },
            goto="review_node"
        )

    decision = human_response.get("decision")

    # Approve the original draft
    if decision == "approve":
        return Command(
            update={
                "decision": "approve",
                "validation_message": ""
            },
            goto="finalize_node"
        )

    # Edit and approve the revised draft
    elif decision == "edit":

        revised_draft = human_response.get("draft")

        if not isinstance(revised_draft, str) or not revised_draft.strip():
            return Command(
                update={
                    "validation_message": "Edited draft cannot be empty."
                },
                goto="review_node"
            )

        return Command(
            update={
                "draft": revised_draft.strip(),
                "decision": "edit",
                "validation_message": ""
            },
            goto="finalize_node"
        )

    # Reject the draft
    elif decision == "reject":
        return Command(
            update={
                "decision": "reject",
                "validation_message": ""
            },
            goto="reject_node"
        )

    # Invalid decision: request review again
    return Command(
        update={
            "validation_message": "Choose approve, edit or reject."
        },
        goto="review_node"
    )


# 4. Finalization node
def finalize_node(state: ReviewState):

    return {
        "final_output": state["draft"],
        "status": "completed"
    }


# 5. Rejection node
def reject_node(state: ReviewState):

    return {
        "final_output": "Study plan rejected by the user.",
        "status": "rejected"
    }


# 6. Build the graph
builder = StateGraph(ReviewState)

builder.add_node("create_draft", create_draft)
builder.add_node("review_node", review_node)
builder.add_node("finalize_node", finalize_node)
builder.add_node("reject_node", reject_node)

builder.add_edge(START, "create_draft")
builder.add_edge("create_draft", "review_node")

builder.add_edge("finalize_node", END)
builder.add_edge("reject_node", END)


# 7. Main application
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--thread",
        help="Resume an existing workflow"
    )

    args = parser.parse_args()

    thread_id = args.thread or str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Persistent SQLite checkpointing
    with SqliteSaver.from_conn_string(
        "human_review.sqlite"
    ) as checkpointer:

        app = builder.compile(
            checkpointer=checkpointer
        )

        print(f"\nThread ID: {thread_id}")

        # Start a new workflow
        if not args.thread:

            topic = input("Enter study topic: ").strip()

            if not topic:
                print("Study topic cannot be empty.")
                return

            initial_state = {
                "topic": topic,
                "draft": "",
                "decision": "",
                "final_output": "",
                "status": "started",
                "validation_message": ""
            }

            app.invoke(initial_state, config)

        # Retrieve saved workflow state
        snapshot = app.get_state(config)

        if not snapshot.values:
            print("No workflow found for this thread.")
            return

        # Handle pending interruptions
        while snapshot.interrupts:

            payload = snapshot.interrupts[0].value

            print("\n--- HUMAN REVIEW REQUIRED ---")
            print(payload["draft"])
            print("\n" + payload["question"])

            if payload["message"]:
                print(payload["message"])

            decision = input(
                "Approve / Edit / Reject / Exit: "
            ).strip().lower()

            if decision == "exit":
                print("Workflow paused and saved.")
                print(f"Resume thread: {thread_id}")
                return

            response = {
                "decision": decision
            }

            if decision == "edit":
                response["draft"] = input(
                    "Enter your revised and approved study plan: "
                )

            # Resume the same workflow
            app.invoke(
                Command(resume=response),
                config
            )

            snapshot = app.get_state(config)

        # Display final state
        print("\n--- FINAL STATE ---")
        print("Status:", snapshot.values["status"])
        print("Decision:", snapshot.values["decision"])
        print("Output:", snapshot.values["final_output"])


if __name__ == "__main__":
    main()