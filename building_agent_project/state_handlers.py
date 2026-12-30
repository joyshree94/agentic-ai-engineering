import operator

from typing import Annotated, Any, Literal

from typing_extensions import TypedDict, NotRequired

from pydantic import (
    BaseModel,
    Field,
    ValidationError
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.types import Command


# 1. Define structured learning plan
class LearningPlan(BaseModel):

    summary: str = Field(min_length=1)

    steps: list[str] = Field(min_length=2)


# 2. Define shared graph state
class GraphState(TypedDict):

    topic: str

    mode: str

    status: str

    fallback_used: bool

    error: str

    fallback_reason: str

    history: Annotated[
        list[str],
        operator.add
    ]

    raw_result: NotRequired[
        dict[str, Any]
    ]

    plan: NotRequired[
        dict[str, Any]
    ]


# 3. Simulate a processing service
def generate_learning_plan(topic, mode):

    if mode == "service_error":

        raise TimeoutError(
            "Learning plan service unavailable."
        )


    if mode == "invalid_output":

        return {

            "summary": f"Learn {topic}.",

            "steps": []

        }


    return {

        "summary": f"Learn the fundamentals of {topic}.",

        "steps": [

            f"Understand the basic concepts of {topic}.",

            "Study practical examples.",

            "Build a small project."

        ]

    }


# 4. Define validation handler
def validation_handler(

    state: GraphState

) -> Command[Literal[

    "processing_handler",

    "reject_handler"

]]:


    print("--- VALIDATION HANDLER ---")


    if not state["topic"].strip():

        return Command(

            update={

                "status": "failed",

                "error": "Topic cannot be empty.",

                "history": [
                    "Input validation failed"
                ]

            },

            goto="reject_handler"

        )


    if state["mode"] not in [

        "success",

        "invalid_output",

        "service_error"

    ]:

        return Command(

            update={

                "status": "failed",

                "error": "Invalid processing mode.",

                "history": [
                    "Processing mode validation failed"
                ]

            },

            goto="reject_handler"

        )


    return Command(

        update={

            "topic": state["topic"].strip(),

            "status": "validated",

            "history": [
                "Input validated"
            ]

        },

        goto="processing_handler"

    )


# 5. Define processing handler
def processing_handler(

    state: GraphState

) -> Command[Literal[

    "output_handler",

    "fallback_handler"

]]:


    print("--- PROCESSING HANDLER ---")


    try:

        result = generate_learning_plan(

            state["topic"],

            state["mode"]

        )

        return Command(

            update={

                "raw_result": result,

                "status": "processing",

                "history": [
                    "Learning plan generated"
                ]

            },

            goto="output_handler"

        )


    except TimeoutError:

        return Command(

            update={

                "status": "fallback_required",

                "fallback_reason": (

                    "Learning plan service unavailable."

                ),

                "history": [
                    "Processing service failed"
                ]

            },

            goto="fallback_handler"

        )


# 6. Define output validation handler
def output_handler(

    state: GraphState

) -> Command[Literal[

    "finalize_handler",

    "fallback_handler"

]]:


    print("--- OUTPUT VALIDATION HANDLER ---")


    try:

        validated_plan = LearningPlan.model_validate(

            state["raw_result"]

        )


        return Command(

            update={

                "plan": validated_plan.model_dump(),

                "status": "verified",

                "history": [
                    "Generated output validated"
                ]

            },

            goto="finalize_handler"

        )


    except ValidationError:

        return Command(

            update={

                "status": "fallback_required",

                "fallback_reason": (

                    "Generated output failed schema validation."

                ),

                "history": [
                    "Generated output rejected"
                ]

            },

            goto="fallback_handler"

        )


# 7. Define fallback handler
def fallback_handler(state: GraphState):

    print("--- FALLBACK HANDLER ---")


    fallback_plan = LearningPlan(

        summary=(

            f"Basic learning plan for {state['topic']}."

        ),

        steps=[

            "Review introductory materials.",

            "Practice the fundamental concepts.",

            "Complete a small exercise."

        ]

    )


    return {

        "plan": fallback_plan.model_dump(),

        "status": "fallback_ready",

        "fallback_used": True,

        "history": [
            "Validated fallback plan generated"
        ]

    }


# 8. Define rejection handler
def reject_handler(state: GraphState):

    print("--- REJECT HANDLER ---")


    return {

        "status": "failed",

        "history": [
            "Invalid request rejected"
        ]

    }


# 9. Define finalization handler
def finalize_handler(state: GraphState):

    print("--- FINALIZATION HANDLER ---")


    if state["fallback_used"]:

        status = "completed_with_fallback"

    else:

        status = "completed"


    return {

        "status": status,

        "history": [
            "Workflow finalized"
        ]

    }


# 10. Create workflow
workflow = StateGraph(GraphState)


# 11. Register handler nodes
workflow.add_node(

    "validation_handler",

    validation_handler

)

workflow.add_node(

    "processing_handler",

    processing_handler

)

workflow.add_node(

    "output_handler",

    output_handler

)

workflow.add_node(

    "fallback_handler",

    fallback_handler

)

workflow.add_node(

    "reject_handler",

    reject_handler

)

workflow.add_node(

    "finalize_handler",

    finalize_handler

)


# 12. Connect workflow
workflow.add_edge(

    START,

    "validation_handler"

)


workflow.add_edge(

    "fallback_handler",

    "finalize_handler"

)


workflow.add_edge(

    "finalize_handler",

    END

)


workflow.add_edge(

    "reject_handler",

    END

)


# 13. Compile graph
app = workflow.compile()


# 14. Execute application
if __name__ == "__main__":

    topic = input("Enter a learning topic: ")


    mode = input(

        "Enter mode "

        "(success/invalid_output/service_error): "

    ).strip().lower() or "success"


    initial_state = {

        "topic": topic,

        "mode": mode,

        "status": "received",

        "fallback_used": False,

        "error": "",

        "fallback_reason": "",

        "history": [
            "Request received"
        ]

    }


    result = app.invoke(initial_state)


    print("\n--- FINAL LEARNING PLAN ---")


    if result["status"] == "failed":

        print(result["error"])


    else:

        plan = result["plan"]

        print("Summary:", plan["summary"])


        for index, step in enumerate(

            plan["steps"],

            start=1

        ):

            print(f"{index}. {step}")


    print("\n--- FINAL AGENT STATE ---")

    print("Status:", result["status"])

    print("Fallback used:", result["fallback_used"])

    print("Fallback reason:", result["fallback_reason"])

    print("Error:", result["error"])


    print("\n--- EXECUTION HISTORY ---")


    for event in result["history"]:

        print("-", event)