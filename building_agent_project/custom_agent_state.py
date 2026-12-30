import operator

from typing import Annotated, Literal
from typing_extensions import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END


# 1. Define possible agent statuses
AgentStatus = Literal[
    "received",
    "validated",
    "processing",
    "completed",
    "failed"
]


# 2. Define custom agent state
class AgentState(TypedDict):

    user_input: str

    instructions: str

    status: AgentStatus

    progress: int

    history: Annotated[list[str], operator.add]

    cleaned_input: NotRequired[str]

    word_count: NotRequired[int]

    result: NotRequired[str]

    error: NotRequired[str]


# 3. Validate input
def validate_input(state: AgentState):

    print("--- VALIDATING INPUT ---")

    if not state["user_input"].strip():

        return {
            "status": "failed",
            "error": "Input cannot be empty.",
            "history": ["Input validation failed"]
        }

    if state["instructions"] not in ["uppercase", "lowercase"]:

        return {
            "status": "failed",
            "error": "Invalid processing instruction.",
            "history": ["Instruction validation failed"]
        }

    return {
        "status": "validated",
        "progress": 25,
        "history": ["Input and instructions validated"]
    }


# 4. Define routing function
def route_input(state: AgentState):

    if state["status"] == "failed":
        return "reject"

    return "continue"


# 5. Clean input
def clean_text(state: AgentState):

    print("--- CLEANING TEXT ---")

    cleaned_text = " ".join(
        state["user_input"].split()
    )

    return {
        "cleaned_input": cleaned_text,
        "status": "processing",
        "progress": 50,
        "history": ["Text cleaned"]
    }


# 6. Process text
def process_text(state: AgentState):

    print("--- PROCESSING TEXT ---")

    text = state["cleaned_input"]

    word_count = len(text.split())

    if state["instructions"] == "uppercase":
        result = text.upper()

    else:
        result = text.lower()

    return {
        "word_count": word_count,
        "result": result,
        "progress": 75,
        "history": ["Text processed"]
    }


# 7. Finalize result
def finalize_result(state: AgentState):

    print("--- FINALIZING RESULT ---")

    return {
        "status": "completed",
        "progress": 100,
        "history": ["Task completed"]
    }


# 8. Create workflow
workflow = StateGraph(AgentState)


# 9. Register nodes
workflow.add_node("validate_input", validate_input)

workflow.add_node("clean_text", clean_text)

workflow.add_node("process_text", process_text)

workflow.add_node("finalize_result", finalize_result)


# 10. Connect nodes
workflow.add_edge(START, "validate_input")

workflow.add_conditional_edges(
    "validate_input",
    route_input,
    {
        "continue": "clean_text",
        "reject": END
    }
)

workflow.add_edge("clean_text", "process_text")

workflow.add_edge("process_text", "finalize_result")

workflow.add_edge("finalize_result", END)


# 11. Compile workflow
app = workflow.compile()


# 12. Execute application
if __name__ == "__main__":

    user_input = input("Enter your text: ")

    instructions = input(
        "Enter instruction (uppercase/lowercase): "
    ).strip().lower()

    initial_state = {
        "user_input": user_input,
        "instructions": instructions,
        "status": "received",
        "progress": 0,
        "history": ["Request received"]
    }

    final_state = app.invoke(initial_state)

    print("\n--- FINAL AGENT STATE ---")

    for key, value in final_state.items():
        print(f"{key}: {value}")

    print("\n--- EXECUTION HISTORY ---")

    for event in final_state["history"]:
        print("-", event)