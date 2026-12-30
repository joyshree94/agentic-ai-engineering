import operator

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define shared state
class WorkflowState(TypedDict):

    task: str

    status: str

    latest_action: list[str]

    history: Annotated[list[str], operator.add]


# 2. Define planning node
def planning_node(state: WorkflowState):

    print("Planning task:", state["task"])

    return {
        "status": "Planned",
        "latest_action": ["Planning completed"],
        "history": ["Planning completed"]
    }


# 3. Define processing node
def processing_node(state: WorkflowState):

    print("Processing task:", state["task"])

    return {
        "status": "Processed",
        "latest_action": ["Processing completed"],
        "history": ["Processing completed"]
    }


# 4. Define review node
def review_node(state: WorkflowState):

    print("Reviewing task:", state["task"])

    return {
        "status": "Completed",
        "latest_action": ["Review completed"],
        "history": ["Review completed"]
    }


# 5. Create graph
workflow = StateGraph(WorkflowState)


# 6. Register nodes
workflow.add_node("planning", planning_node)

workflow.add_node("processing", processing_node)

workflow.add_node("review", review_node)


# 7. Connect nodes
workflow.add_edge(START, "planning")

workflow.add_edge("planning", "processing")

workflow.add_edge("processing", "review")

workflow.add_edge("review", END)


# 8. Compile graph
app = workflow.compile()


# 9. Execute application
if __name__ == "__main__":

    task = input("Enter your task: ")

    result = app.invoke({
        "task": task,
        "status": "Pending",
        "latest_action": [],
        "history": []
    })

    print("\n--- FINAL STATE ---")
    print(result)

    print("\n--- CURRENT STATUS ---")
    print(result["status"])

    print("\n--- LATEST ACTION WITHOUT REDUCER ---")
    print(result["latest_action"])

    print("\n--- COMPLETE HISTORY WITH REDUCER ---")

    for action in result["history"]:
        print("-", action)