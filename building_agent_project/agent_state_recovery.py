import operator
import argparse

from typing import Annotated, Literal

from typing_extensions import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END
)


# 1. Define agent statuses
AgentStatus = Literal[
    "received",
    "executing",
    "retrying",
    "succeeded",
    "completed",
    "failed"
]


# 2. Define custom agent state
class AgentState(TypedDict):

    task: str

    status: AgentStatus

    attempts: int

    max_attempts: int

    failures_before_success: int

    permanent_failure: bool

    retryable: bool

    last_error: str

    result: str

    error_history: Annotated[
        list[str],
        operator.add
    ]

    execution_history: Annotated[
        list[str],
        operator.add
    ]


# 3. Simulate an external service
def simulate_service(
    task,
    attempt,
    failures_before_success,
    permanent_failure
):

    if permanent_failure:

        raise ValueError(
            "Invalid service configuration."
        )

    if attempt <= failures_before_success:

        raise TimeoutError(
            "Temporary service timeout."
        )

    return f"Successfully completed task: {task}"


# 4. Execute task
def execute_task(state: AgentState):

    attempt = state["attempts"] + 1

    print(f"\n--- ATTEMPT {attempt} ---")

    try:

        result = simulate_service(

            state["task"],

            attempt,

            state["failures_before_success"],

            state["permanent_failure"]

        )

        print("Task succeeded.")

        return {

            "attempts": attempt,

            "status": "succeeded",

            "result": result,

            "retryable": False,

            "last_error": "",

            "execution_history": [
                f"Attempt {attempt} succeeded"
            ]

        }


    except TimeoutError as error:

        print("Temporary error:", error)

        return {

            "attempts": attempt,

            "status": "failed",

            "retryable": True,

            "last_error": str(error),

            "error_history": [
                f"Attempt {attempt}: {error}"
            ],

            "execution_history": [
                f"Attempt {attempt} failed temporarily"
            ]

        }


    except ValueError as error:

        print("Permanent error:", error)

        return {

            "attempts": attempt,

            "status": "failed",

            "retryable": False,

            "last_error": str(error),

            "error_history": [
                f"Attempt {attempt}: {error}"
            ],

            "execution_history": [
                f"Attempt {attempt} failed permanently"
            ]

        }


# 5. Define recovery routing
def route_after_execution(state: AgentState):

    if state["status"] == "succeeded":

        return "success"


    if (
        state["retryable"]

        and

        state["attempts"] < state["max_attempts"]
    ):

        return "retry"


    return "failure"


# 6. Prepare next retry
def prepare_retry(state: AgentState):

    print("Recoverable error. Retrying...")

    return {

        "status": "retrying",

        "execution_history": [
            f"Preparing attempt {state['attempts'] + 1}"
        ]

    }


# 7. Finalize successful execution
def finalize_success(state: AgentState):

    print("Workflow completed successfully.")

    return {

        "status": "completed",

        "execution_history": [
            "Workflow completed"
        ]

    }


# 8. Finalize failed execution
def finalize_failure(state: AgentState):

    if state["retryable"]:

        reason = "Maximum attempts reached."

    else:

        reason = "Non-retryable error."


    print(reason)

    return {

        "status": "failed",

        "retryable": False,

        "execution_history": [
            f"Workflow stopped: {reason}"
        ]

    }


# 9. Create workflow
workflow = StateGraph(AgentState)


# 10. Register nodes
workflow.add_node(
    "execute_task",
    execute_task
)

workflow.add_node(
    "prepare_retry",
    prepare_retry
)

workflow.add_node(
    "finalize_success",
    finalize_success
)

workflow.add_node(
    "finalize_failure",
    finalize_failure
)


# 11. Connect nodes
workflow.add_edge(
    START,
    "execute_task"
)

workflow.add_conditional_edges(

    "execute_task",

    route_after_execution,

    {

        "success": "finalize_success",

        "retry": "prepare_retry",

        "failure": "finalize_failure"

    }

)

workflow.add_edge(
    "prepare_retry",
    "execute_task"
)

workflow.add_edge(
    "finalize_success",
    END
)

workflow.add_edge(
    "finalize_failure",
    END
)


# 12. Compile workflow
app = workflow.compile()


# 13. Execute application
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        default="Generate an AI report"
    )

    parser.add_argument(
        "--failures",
        type=int,
        default=2
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        choices=range(1, 6),
        default=3
    )

    parser.add_argument(
        "--permanent-error",
        action="store_true"
    )

    args = parser.parse_args()


    if not args.task.strip():

        parser.error("Task cannot be empty.")


    if args.failures < 0:

        parser.error("Failures cannot be negative.")


    initial_state = {

        "task": args.task,

        "status": "received",

        "attempts": 0,

        "max_attempts": args.max_attempts,

        "failures_before_success": args.failures,

        "permanent_failure": args.permanent_error,

        "retryable": False,

        "last_error": "",

        "result": "",

        "error_history": [],

        "execution_history": [
            "Task received"
        ]

    }


    final_state = app.invoke(

        initial_state,

        config={
            "recursion_limit": (
                2 * args.max_attempts + 5
            )
        }

    )


    print("\n--- FINAL AGENT STATE ---")

    print("Status:", final_state["status"])

    print("Attempts:", final_state["attempts"])

    print(
        "Maximum attempts:",
        final_state["max_attempts"]
    )

    print("Result:", final_state["result"])

    print("Last error:", final_state["last_error"])


    print("\n--- ERROR HISTORY ---")

    for error in final_state["error_history"]:

        print("-", error)


    print("\n--- EXECUTION HISTORY ---")

    for event in final_state["execution_history"]:

        print("-", event)