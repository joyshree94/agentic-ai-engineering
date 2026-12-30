from typing import Literal
from typing_extensions import TypedDict, NotRequired

from langgraph.graph import (
    StateGraph,
    START,
    END
)


# 1. Define input schema
class InputState(TypedDict):

    topic: str

    level: str


# 2. Define output schema
class OutputState(TypedDict):

    status: str

    result: str

    error: str


# 3. Define internal workflow state
class WorkflowState(InputState, OutputState):

    normalized_topic: NotRequired[str]

    normalized_level: NotRequired[str]

    validation_error: NotRequired[str]

    internal_notes: NotRequired[str]


# 4. Validate and normalize input
def validate_request(state: WorkflowState):

    topic = state.get("topic", "")

    level = state.get("level", "")


    if not isinstance(topic, str) or not topic.strip():

        return {

            "validation_error": "Topic cannot be empty."

        }


    if not isinstance(level, str):

        return {

            "validation_error": "Invalid experience level."

        }


    normalized_topic = " ".join(topic.split())

    normalized_level = level.strip().lower()


    if normalized_level not in [

        "beginner",

        "intermediate",

        "advanced"

    ]:

        return {

            "validation_error": "Invalid experience level."

        }


    return {

        "normalized_topic": normalized_topic,

        "normalized_level": normalized_level,

        "validation_error": "",

        "internal_notes": "Input successfully validated."

    }


# 5. Define routing function
def route_request(
    state: WorkflowState
) -> Literal["process", "reject"]:

    if state["validation_error"]:

        return "reject"

    return "process"


# 6. Process valid request
def process_request(state: WorkflowState):

    topic = state["normalized_topic"]

    level = state["normalized_level"]


    result = (

        f"Learning request accepted: "

        f"{topic} ({level})."

    )


    return {

        "status": "completed",

        "result": result,

        "error": "",

        "internal_notes": "Learning request processed."

    }


# 7. Handle invalid requests
def reject_request(state: WorkflowState):

    return {

        "status": "failed",

        "result": "",

        "error": state["validation_error"],

        "internal_notes": "Request rejected."

    }


# 8. Create graph with multiple schemas
workflow = StateGraph(

    WorkflowState,

    input_schema=InputState,

    output_schema=OutputState

)


# 9. Register nodes
workflow.add_node(

    "validate_request",

    validate_request

)

workflow.add_node(

    "process_request",

    process_request

)

workflow.add_node(

    "reject_request",

    reject_request

)


# 10. Connect nodes
workflow.add_edge(

    START,

    "validate_request"

)


workflow.add_conditional_edges(

    "validate_request",

    route_request,

    {

        "process": "process_request",

        "reject": "reject_request"

    }

)


workflow.add_edge(

    "process_request",

    END

)


workflow.add_edge(

    "reject_request",

    END

)


# 11. Compile workflow
app = workflow.compile()


# 12. Execute application
if __name__ == "__main__":

    topic = input("Enter learning topic: ")

    level = input(

        "Enter level (beginner/intermediate/advanced): "

    )


    initial_state = {

        "topic": topic,

        "level": level

    }


    result = app.invoke(initial_state)


    print("\n--- FINAL OUTPUT ---")


    for key, value in result.items():

        print(f"{key}: {value}")