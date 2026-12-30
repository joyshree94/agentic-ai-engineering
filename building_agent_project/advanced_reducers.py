import operator

from typing import Annotated

from typing_extensions import TypedDict, NotRequired

from langgraph.graph import (
    StateGraph,
    START,
    END
)


# 1. Define custom dictionary reducer
def merge_dicts(

    existing: dict[str, str],

    new: dict[str, str]

) -> dict[str, str]:

    merged = existing.copy()


    for key, value in new.items():

        if key in merged and merged[key] != value:

            raise ValueError(

                f"Conflicting state update for key: {key}"

            )

        merged[key] = value


    return dict(sorted(merged.items()))


# 2. Define custom unique-list reducer
def merge_unique(

    existing: list[str],

    new: list[str]

) -> list[str]:

    return sorted(set(existing + new))


# 3. Define graph state
class GraphState(TypedDict):

    topic: str

    results: Annotated[

        dict[str, str],

        merge_dicts

    ]

    completed_nodes: Annotated[

        list[str],

        merge_unique

    ]

    total_points: Annotated[

        int,

        operator.add

    ]

    final_report: NotRequired[str]


# 4. Define overview node
def overview_node(state: GraphState):

    print("--- GENERATING OVERVIEW ---")

    topic = state["topic"]


    return {

        "results": {

            "overview": (

                f"Start with the core concepts of {topic}."

            )

        },

        "completed_nodes": ["overview"],

        "total_points": 2

    }


# 5. Define prerequisites node
def prerequisites_node(state: GraphState):

    print("--- GENERATING PREREQUISITES ---")

    topic = state["topic"]


    return {

        "results": {

            "prerequisites": (

                "Review the basic terminology and "

                f"relevant foundations for {topic}."

            )

        },

        "completed_nodes": ["prerequisites"],

        "total_points": 1

    }


# 6. Define study plan node
def study_plan_node(state: GraphState):

    print("--- GENERATING STUDY PLAN ---")

    topic = state["topic"]


    return {

        "results": {

            "study_plan": (

                "Study the documentation and "

                f"build a small example with {topic}."

            )

        },

        "completed_nodes": ["study_plan"],

        "total_points": 3

    }


# 7. Combine results
def combine_results(state: GraphState):

    print("--- COMBINING RESULTS ---")

    sections = [

        f"Learning Plan: {state['topic']}",

        f"Overview: {state['results']['overview']}",

        f"Prerequisites: {state['results']['prerequisites']}",

        f"Study Plan: {state['results']['study_plan']}"

    ]


    report = "\n\n".join(sections)


    return {

        "final_report": report

    }


# 8. Create workflow
workflow = StateGraph(GraphState)


# 9. Register nodes
workflow.add_node(

    "overview",

    overview_node

)

workflow.add_node(

    "prerequisites",

    prerequisites_node

)

workflow.add_node(

    "study_plan",

    study_plan_node

)

workflow.add_node(

    "combine_results",

    combine_results

)


# 10. Fan-out: execute parallel nodes
workflow.add_edge(

    START,

    "overview"

)

workflow.add_edge(

    START,

    "prerequisites"

)

workflow.add_edge(

    START,

    "study_plan"

)


# 11. Fan-in: wait for all nodes
workflow.add_edge(

    [

        "overview",

        "prerequisites",

        "study_plan"

    ],

    "combine_results"

)


# 12. Connect final node
workflow.add_edge(

    "combine_results",

    END

)


# 13. Compile graph
app = workflow.compile()


# 14. Execute application
if __name__ == "__main__":

    topic = input("Enter learning topic: ").strip()


    if not topic:

        print("Topic cannot be empty.")


    else:

        initial_state = {

            "topic": topic,

            "results": {},

            "completed_nodes": [],

            "total_points": 0

        }


        result = app.invoke(initial_state)


        print("\n--- FINAL LEARNING PLAN ---")

        print(result["final_report"])


        print("\n--- MERGED RESULTS ---")

        print(result["results"])


        print("\n--- COMPLETED NODES ---")

        print(result["completed_nodes"])


        print("\n--- TOTAL POINTS ---")

        print(result["total_points"])