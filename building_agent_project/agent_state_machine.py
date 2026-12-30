from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


# 1. Define possible agent statuses
AgentStatus = Literal[
    "received",
    "ready",
    "processing",
    "completed",
    "failed"
]


# 2. Define agent state
class AgentState(TypedDict):

    user_input: str

    status: AgentStatus

    result: str

    error: str


# 3. Validate user input
def validate_input(state: AgentState):

    print("Current state:", state["status"])

    if not state["user_input"].strip():

        return {
            "status": "failed",
            "error": "User input cannot be empty."
        }

    print("Input successfully validated.")

    return {
        "status": "ready"
    }


# 4. Define routing function
def route_task(state: AgentState):

    if state["status"] == "failed":
        return "reject"

    return "process"


# 5. Process the task
def process_task(state: AgentState):

    print("Current state:", state["status"])
    print("Processing user request...")

    result = f"Successfully processed: {state['user_input']}"

    return {
        "status": "processing",
        "result": result
    }


# 6. Complete the task
def complete_task(state: AgentState):

    print("Current state:", state["status"])
    print("Task completed.")

    return {
        "status": "completed"
    }


# 7. Create the workflow
workflow = StateGraph(AgentState)


# 8. Register nodes
workflow.add_node("validate_input", validate_input)

workflow.add_node("process_task", process_task)

workflow.add_node("complete_task", complete_task)


# 9. Connect nodes
workflow.add_edge(START, "validate_input")

workflow.add_conditional_edges(
    "validate_input",
    route_task,
    {
        "process": "process_task",
        "reject": END
    }
)

workflow.add_edge(
    "process_task",
    "complete_task"
)

workflow.add_edge(
    "complete_task",
    END
)


# 10. Compile the graph
app = workflow.compile()


# 11. Execute the application
if __name__ == "__main__":

    user_input = input("Enter your task: ")

    initial_state = {
        "user_input": user_input,
        "status": "received",
        "result": "",
        "error": ""
    }

    final_state = app.invoke(initial_state)

    print("\n--- FINAL AGENT STATE ---")

    for key, value in final_state.items():
        print(f"{key}: {value}")