from dotenv import load_dotenv

from typing_extensions import TypedDict, NotRequired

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


# 3. Define shared state
class ReportState(TypedDict):

    topic: str

    outline: NotRequired[str]

    draft: NotRequired[str]

    final_report: NotRequired[str]


# 4. Define planning prompt
planning_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an AI report planner. "
        "Create a clear and organized report outline."
    ),
    (
        "human",
        "Create an outline for a report about {topic}."
    )
])


# 5. Define writing prompt
writing_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an educational report writer. "
        "Write a clear report based on the provided outline. "
        "Do not invent facts or sources."
    ),
    (
        "human",
        "Topic: {topic}\n\nOutline:\n{outline}"
    )
])


# 6. Define review prompt
review_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a report reviewer. "
        "Improve clarity, organization and correctness. "
        "Return the improved report."
    ),
    (
        "human",
        "Topic: {topic}\n\nDraft report:\n{draft}"
    )
])


# 7. Create LCEL chains
planning_chain = planning_prompt | llm | StrOutputParser()

writing_chain = writing_prompt | llm | StrOutputParser()

review_chain = review_prompt | llm | StrOutputParser()


# 8. Define planning node
def planning_node(state: ReportState):

    print("\n--- PLANNING NODE ---")

    outline = planning_chain.invoke({
        "topic": state["topic"]
    })

    return {
        "outline": outline
    }


# 9. Define writing node
def writing_node(state: ReportState):

    print("\n--- WRITING NODE ---")

    draft = writing_chain.invoke({
        "topic": state["topic"],
        "outline": state["outline"]
    })

    return {
        "draft": draft
    }


# 10. Define review node
def review_node(state: ReportState):

    print("\n--- REVIEW NODE ---")

    final_report = review_chain.invoke({
        "topic": state["topic"],
        "draft": state["draft"]
    })

    return {
        "final_report": final_report
    }


# 11. Create graph
workflow = StateGraph(ReportState)


# 12. Register nodes
workflow.add_node("planning", planning_node)

workflow.add_node("writing", writing_node)

workflow.add_node("review", review_node)


# 13. Connect nodes
workflow.add_edge(START, "planning")

workflow.add_edge("planning", "writing")

workflow.add_edge("writing", "review")

workflow.add_edge("review", END)


# 14. Compile graph
app = workflow.compile()


# 15. Execute application
if __name__ == "__main__":

    topic = input("Enter report topic: ").strip()

    if not topic:

        print("Error: Please enter a topic.")

    else:

        result = app.invoke({
            "topic": topic
        })

        print("\n--- GENERATED OUTLINE ---")
        print(result["outline"])

        print("\n--- DRAFT REPORT ---")
        print(result["draft"])

        print("\n--- FINAL REPORT ---")
        print(result["final_report"])