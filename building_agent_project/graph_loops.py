from dotenv import load_dotenv

from typing import Literal
from typing_extensions import TypedDict, NotRequired

from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, START, END


# 1. Load environment variables
load_dotenv()


# 2. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)


# 3. Define stopping conditions
QUALITY_THRESHOLD = 8

MAX_ATTEMPTS = 3


# 4. Define structured evaluation output
class EvaluationResult(BaseModel):

    score: int = Field(
        ge=1,
        le=10,
        description="Quality score from 1 to 10"
    )

    feedback: str = Field(
        description="Specific suggestions for improvement"
    )


# 5. Define shared state
class ReportState(TypedDict):

    topic: str

    draft: str

    feedback: str

    attempts: int

    score: NotRequired[int]

    termination_reason: NotRequired[str]


# 6. Define writing prompt
writing_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an educational report writer.

        If no previous draft is available, create a report.
        Otherwise, revise the previous draft using the feedback.

        Maintain clarity, relevance and organization.
        Do not invent facts or sources.
        """
    ),
    (
        "human",
        """
        Topic: {topic}

        Previous draft:
        {draft}

        Feedback:
        {feedback}
        """
    )
])


# 7. Define evaluation prompt
evaluation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a critical report evaluator.

        Evaluate the report based on:
        1. Clarity
        2. Relevance
        3. Organization
        4. Apparent factual accuracy

        Give an overall score from 1 to 10.
        Provide specific feedback for improvement.
        """
    ),
    (
        "human",
        """
        Topic: {topic}

        Report:
        {draft}
        """
    )
])


# 8. Create LCEL chains
writing_chain = writing_prompt | llm | StrOutputParser()

evaluation_chain = (
    evaluation_prompt
    | llm.with_structured_output(
        EvaluationResult,
        method="function_calling"
    )
)


# 9. Generate or revise report
def writing_node(state: ReportState):

    attempt = state["attempts"] + 1

    print(f"\n--- WRITING ATTEMPT {attempt} ---")

    draft = writing_chain.invoke({
        "topic": state["topic"],
        "draft": state["draft"],
        "feedback": state["feedback"]
    })

    return {
        "draft": draft,
        "attempts": attempt
    }


# 10. Evaluate generated report
def evaluation_node(state: ReportState):

    evaluation = evaluation_chain.invoke({
        "topic": state["topic"],
        "draft": state["draft"]
    })

    print("Quality score:", evaluation.score)
    print("Feedback:", evaluation.feedback)

    return {
        "score": evaluation.score,
        "feedback": evaluation.feedback
    }


# 11. Define conditional routing
def route_report(
    state: ReportState
) -> Literal["revise", "finish"]:

    if state["score"] >= QUALITY_THRESHOLD:

        return "finish"

    if state["attempts"] >= MAX_ATTEMPTS:

        return "finish"

    return "revise"


# 12. Define finalization node
def finalize_node(state: ReportState):

    if state["score"] >= QUALITY_THRESHOLD:

        reason = "Quality threshold reached."

    else:

        reason = (
            "Maximum attempts reached. "
            "Quality threshold not reached."
        )

    return {
        "termination_reason": reason
    }


# 13. Create graph
workflow = StateGraph(ReportState)


# 14. Register nodes
workflow.add_node("writing", writing_node)

workflow.add_node("evaluation", evaluation_node)

workflow.add_node("finalize", finalize_node)


# 15. Define normal edges
workflow.add_edge(START, "writing")

workflow.add_edge("writing", "evaluation")


# 16. Define cyclic conditional edges
workflow.add_conditional_edges(
    "evaluation",
    route_report,
    {
        "revise": "writing",
        "finish": "finalize"
    }
)


# 17. Define termination
workflow.add_edge("finalize", END)


# 18. Compile graph
app = workflow.compile()


# 19. Execute application
if __name__ == "__main__":

    topic = input("Enter report topic: ").strip()

    if not topic:

        print("Error: Please enter a topic.")

    else:

        result = app.invoke(
            {
                "topic": topic,
                "draft": "",
                "feedback": "",
                "attempts": 0
            },
            config={
                "recursion_limit": 20
            }
        )

        print("\n--- FINAL REPORT ---")
        print(result["draft"])

        print("\nFinal score:", result["score"])
        print("Total attempts:", result["attempts"])
        print("Final feedback:", result["feedback"])
        print("Termination:", result["termination_reason"])