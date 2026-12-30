import operator

from typing import Annotated
from typing_extensions import TypedDict, NotRequired

from dotenv import load_dotenv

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


# 3. Define report section structure
class ReportSection(TypedDict):

    name: str

    content: str


# 4. Define shared state with reducer
class ReportState(TypedDict):

    topic: str

    sections: Annotated[
        list[ReportSection],
        operator.add
    ]

    final_report: NotRequired[str]


# 5. Define reusable prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an educational report writer.
        Write only the requested section.
        Be clear, concise and accurate.
        Do not invent facts or sources.
        """
    ),
    (
        "human",
        "Topic: {topic}\n"
        "Section to generate: {section}"
    )
])


# 6. Create LCEL chain
chain = prompt | llm | StrOutputParser()


# 7. Define explanation node
def explanation_node(state: ReportState):

    print("Generating explanation...")

    result = chain.invoke({
        "topic": state["topic"],
        "section": "Explanation and key concepts"
    })

    return {
        "sections": [
            {
                "name": "Explanation",
                "content": result
            }
        ]
    }


# 8. Define advantages node
def advantages_node(state: ReportState):

    print("Generating advantages...")

    result = chain.invoke({
        "topic": state["topic"],
        "section": "Advantages and benefits"
    })

    return {
        "sections": [
            {
                "name": "Advantages",
                "content": result
            }
        ]
    }


# 9. Define limitations node
def limitations_node(state: ReportState):

    print("Generating limitations...")

    result = chain.invoke({
        "topic": state["topic"],
        "section": "Challenges and limitations"
    })

    return {
        "sections": [
            {
                "name": "Limitations",
                "content": result
            }
        ]
    }


# 10. Combine all generated sections
def combine_node(state: ReportState):

    print("Combining all report sections...")

    section_order = {
        "Explanation": 0,
        "Advantages": 1,
        "Limitations": 2
    }

    ordered_sections = sorted(
        state["sections"],
        key=lambda section: section_order[section["name"]]
    )

    report = f"# {state['topic']}\n"

    for section in ordered_sections:

        report += (
            f"\n## {section['name']}\n"
            f"{section['content']}\n"
        )

    return {
        "final_report": report
    }


# 11. Create graph
workflow = StateGraph(ReportState)


# 12. Register nodes
workflow.add_node("explanation", explanation_node)

workflow.add_node("advantages", advantages_node)

workflow.add_node("limitations", limitations_node)

workflow.add_node("combine", combine_node)


# 13. Define fan-out
workflow.add_edge(START, "explanation")

workflow.add_edge(START, "advantages")

workflow.add_edge(START, "limitations")


# 14. Define fan-in
workflow.add_edge(
    [
        "explanation",
        "advantages",
        "limitations"
    ],
    "combine"
)


# 15. Define termination
workflow.add_edge("combine", END)


# 16. Compile graph
app = workflow.compile()


# 17. Execute application
if __name__ == "__main__":

    topic = input("Enter report topic: ").strip()

    if not topic:

        print("Error: Please enter a topic.")

    else:

        result = app.invoke({
            "topic": topic,
            "sections": []
        })

        print("\n--- FINAL REPORT ---")
        print(result["final_report"])

        print("\nTotal sections:", len(result["sections"]))