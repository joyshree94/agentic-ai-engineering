from dotenv import load_dotenv

from typing import Literal
from typing_extensions import TypedDict, NotRequired

from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage

from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError


# 1. Import previously compiled graphs
from parallel_graph import app as report_app

from graph_loops import app as reflection_app

from graph_agent import app as calculator_app

from conditional_routing import app as learning_app


# 2. Load environment variables
load_dotenv()


# 3. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 4. Define routing categories
Category = Literal[
    "report",
    "calculation",
    "learning"
]


# 5. Define structured routing output
class WorkflowDecision(BaseModel):

    category: Category = Field(
        description="The appropriate workflow category"
    )

    topic: str = Field(
        description="Main topic of the user's request"
    )


# 6. Define main graph state
class ApplicationState(TypedDict):

    question: str

    category: NotRequired[Category]

    topic: NotRequired[str]

    draft: NotRequired[str]

    response: NotRequired[str]

    score: NotRequired[int]

    attempts: NotRequired[int]

    termination_reason: NotRequired[str]


# 7. Define classification prompt
classification_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Classify the user's request into one category:

        report:
        Requests to generate educational reports,
        documents or detailed topic summaries.

        calculation:
        Requests for arithmetic or mathematical calculations
        using addition, subtraction, multiplication or division.

        learning:
        Conceptual questions, programming questions,
        greetings and general conversation.

        Extract the main topic of the request.

        Choose the most appropriate category.
        """
    ),
    (
        "human",
        "{question}"
    )
])


# 8. Create classification chain
classification_chain = (
    classification_prompt
    | llm.with_structured_output(
        WorkflowDecision,
        method="function_calling"
    )
)


# 9. Define classification node
def classify_node(state: ApplicationState):

    decision = classification_chain.invoke({
        "question": state["question"]
    })

    print("\n--- REQUEST CLASSIFICATION ---")
    print("Category:", decision.category)
    print("Topic:", decision.topic)

    return {
        "category": decision.category,
        "topic": decision.topic or state["question"]
    }


# 10. Define routing function
def route_request(state: ApplicationState) -> Category:

    return state["category"]


# 11. Execute parallel report subgraph
def generate_report_node(state: ApplicationState):

    print("\n--- PARALLEL REPORT WORKFLOW ---")

    result = report_app.invoke({
        "topic": state["topic"],
        "sections": []
    })

    return {
        "draft": result["final_report"]
    }


# 12. Execute reflection subgraph
def improve_report_node(state: ApplicationState):

    print("\n--- REFLECTION WORKFLOW ---")

    result = reflection_app.invoke(
        {
            "topic": state["topic"],
            "draft": state["draft"],
            "feedback": (
                "Improve clarity, relevance and organization."
            ),
            "attempts": 0
        },
        config={
            "recursion_limit": 20
        }
    )

    return {
        "response": result["draft"],
        "score": result["score"],
        "attempts": result["attempts"],
        "termination_reason": result["termination_reason"]
    }


# 13. Execute mathematical agent subgraph
def calculation_node(state: ApplicationState):

    print("\n--- MATHEMATICAL AGENT ---")

    result = calculator_app.invoke(
        {
            "messages": [
                HumanMessage(content=state["question"])
            ]
        },
        config={
            "recursion_limit": 20
        }
    )

    return {
        "response": str(
            result["messages"][-1].content
        )
    }


# 14. Execute learning assistant subgraph
def learning_node(state: ApplicationState):

    print("\n--- LEARNING WORKFLOW ---")

    result = learning_app.invoke({
        "question": state["question"]
    })

    return {
        "response": result["response"]
    }


# 15. Create main graph
workflow = StateGraph(ApplicationState)


# 16. Register main nodes
workflow.add_node("classify", classify_node)

workflow.add_node(
    "generate_report",
    generate_report_node
)

workflow.add_node(
    "improve_report",
    improve_report_node
)

workflow.add_node(
    "calculation",
    calculation_node
)

workflow.add_node(
    "learning",
    learning_node
)


# 17. Define entry point
workflow.add_edge(START, "classify")


# 18. Define conditional routing
workflow.add_conditional_edges(
    "classify",
    route_request,
    {
        "report": "generate_report",
        "calculation": "calculation",
        "learning": "learning"
    }
)


# 19. Connect report workflow
workflow.add_edge(
    "generate_report",
    "improve_report"
)


# 20. Define termination edges
workflow.add_edge("improve_report", END)

workflow.add_edge("calculation", END)

workflow.add_edge("learning", END)


# 21. Compile main graph
app = workflow.compile()


# 22. Start application
if __name__ == "__main__":

    print("Intelligent Learning and Task Assistant")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":

            print("Goodbye!")
            break

        if not question:

            print("Please enter a valid question.")
            continue

        try:

            result = app.invoke(
                {
                    "question": question
                },
                config={
                    "recursion_limit": 30
                }
            )

            print("\n--- SELECTED WORKFLOW ---")
            print(result["category"])

            print("\n--- FINAL RESPONSE ---")
            print(result["response"])

            if result["category"] == "report":

                print("\nQuality score:", result["score"])
                print("Revision attempts:", result["attempts"])
                print("Termination:", result["termination_reason"])

        except GraphRecursionError:

            print("Error: Workflow execution limit reached.")