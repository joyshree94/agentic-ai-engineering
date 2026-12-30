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
    temperature=0
)


# 3. Define routing categories
Category = Literal[
    "explanation",
    "coding",
    "general"
]


# 4. Define structured routing output
class RouteDecision(BaseModel):

    category: Category = Field(
        description="The most appropriate category for the user's question"
    )


# 5. Define shared state
class AssistantState(TypedDict):

    question: str

    category: NotRequired[Category]

    response: NotRequired[str]


# 6. Define classification prompt
classification_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Classify the user's question into one category:

        explanation:
        Questions about concepts, theory or definitions.

        coding:
        Requests to write, debug or explain programming code.

        general:
        Greetings, casual conversation or other questions.

        Choose the most appropriate category.
        """
    ),
    (
        "human",
        "{question}"
    )
])


# 7. Create structured classification chain
classification_chain = (
    classification_prompt
    | llm.with_structured_output(RouteDecision)
)


# 8. Define specialist prompts
explanation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an AI teacher. Explain concepts clearly "
        "with beginner-friendly examples."
    ),
    (
        "human",
        "{question}"
    )
])


coding_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a Python programming assistant. "
        "Provide relevant code and explain how it works."
    ),
    (
        "human",
        "{question}"
    )
])


general_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful general-purpose assistant."
    ),
    (
        "human",
        "{question}"
    )
])


# 9. Create specialist LCEL chains
explanation_chain = (
    explanation_prompt | llm | StrOutputParser()
)

coding_chain = (
    coding_prompt | llm | StrOutputParser()
)

general_chain = (
    general_prompt | llm | StrOutputParser()
)


# 10. Define classification node
def classify_question(state: AssistantState):

    decision = classification_chain.invoke({
        "question": state["question"]
    })

    print("Detected category:", decision.category)

    return {
        "category": decision.category
    }


# 11. Define routing function
def route_question(state: AssistantState) -> Category:

    return state["category"]


# 12. Define explanation node
def explanation_node(state: AssistantState):

    print("Executing explanation node...")

    response = explanation_chain.invoke({
        "question": state["question"]
    })

    return {
        "response": response
    }


# 13. Define coding node
def coding_node(state: AssistantState):

    print("Executing coding node...")

    response = coding_chain.invoke({
        "question": state["question"]
    })

    return {
        "response": response
    }


# 14. Define general node
def general_node(state: AssistantState):

    print("Executing general node...")

    response = general_chain.invoke({
        "question": state["question"]
    })

    return {
        "response": response
    }


# 15. Create graph
workflow = StateGraph(AssistantState)


# 16. Register nodes
workflow.add_node("classify", classify_question)

workflow.add_node("explanation", explanation_node)

workflow.add_node("coding", coding_node)

workflow.add_node("general", general_node)


# 17. Define entry point
workflow.add_edge(START, "classify")


# 18. Define conditional routing
workflow.add_conditional_edges(
    "classify",
    route_question,
    {
        "explanation": "explanation",
        "coding": "coding",
        "general": "general"
    }
)


# 19. Connect specialist nodes to END
workflow.add_edge("explanation", END)

workflow.add_edge("coding", END)

workflow.add_edge("general", END)


# 20. Compile graph
app = workflow.compile()


# 21. Execute application
if __name__ == "__main__":

    question = input("Enter your question: ").strip()

    if not question:

        print("Error: Please enter a question.")

    else:

        result = app.invoke({
            "question": question
        })

        print("\n--- SELECTED CATEGORY ---")
        print(result["category"])

        print("\n--- FINAL RESPONSE ---")
        print(result["response"])