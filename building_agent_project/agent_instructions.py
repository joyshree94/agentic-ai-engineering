import operator

from dotenv import load_dotenv

from typing import Annotated, Literal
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


# 3. Define trusted system instructions
SYSTEM_INSTRUCTION = (
    "You are an Agentic AI teacher. "
    "Provide accurate educational explanations. "
    "Follow user preferences when appropriate."
)


# 4. Define agent statuses
AgentStatus = Literal[
    "received",
    "validated",
    "processing",
    "completed",
    "failed"
]


# 5. Define agent state
class AgentState(TypedDict):

    user_input: str

    system_instruction: str

    user_instructions: str

    status: AgentStatus

    history: Annotated[list[str], operator.add]

    response: NotRequired[str]

    error: NotRequired[str]


# 6. Create prompt template
prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        "{system_instruction}"
    ),

    (
        "human",
        "Task instructions: {user_instructions}\n"
        "Question: {user_input}"
    )

])


# 7. Create LCEL chain
chain = prompt | llm | StrOutputParser()


# 8. Validate user input
def validate_request(state: AgentState):

    print("--- VALIDATING REQUEST ---")

    if not state["user_input"].strip():

        return {
            "status": "failed",
            "error": "Question cannot be empty.",
            "history": ["Request validation failed"]
        }

    instructions = state["user_instructions"].strip()

    if not instructions:

        instructions = "Explain clearly and concisely."

    return {
        "user_input": state["user_input"].strip(),
        "user_instructions": instructions,
        "status": "validated",
        "history": ["Request and instructions validated"]
    }


# 9. Define routing function
def route_request(state: AgentState):

    if state["status"] == "failed":

        return "reject"

    return "generate"


# 10. Generate LLM response
def generate_response(state: AgentState):

    print("--- GENERATING RESPONSE ---")

    response = chain.invoke({

        "system_instruction": state["system_instruction"],

        "user_instructions": state["user_instructions"],

        "user_input": state["user_input"]

    })

    return {
        "response": response,
        "status": "processing",
        "history": ["LLM response generated"]
    }


# 11. Finalize response
def finalize_response(state: AgentState):

    print("--- FINALIZING RESPONSE ---")

    return {
        "status": "completed",
        "history": ["Response finalized"]
    }


# 12. Create workflow
workflow = StateGraph(AgentState)


# 13. Register nodes
workflow.add_node(
    "validate_request",
    validate_request
)

workflow.add_node(
    "generate_response",
    generate_response
)

workflow.add_node(
    "finalize_response",
    finalize_response
)


# 14. Connect nodes
workflow.add_edge(
    START,
    "validate_request"
)

workflow.add_conditional_edges(
    "validate_request",
    route_request,
    {
        "generate": "generate_response",
        "reject": END
    }
)

workflow.add_edge(
    "generate_response",
    "finalize_response"
)

workflow.add_edge(
    "finalize_response",
    END
)


# 15. Compile workflow
app = workflow.compile()


# 16. Execute application
if __name__ == "__main__":

    user_input = input("Enter your question: ")

    user_instructions = input(
        "Enter additional instructions: "
    )

    initial_state = {
        "user_input": user_input,
        "system_instruction": SYSTEM_INSTRUCTION,
        "user_instructions": user_instructions,
        "status": "received",
        "history": ["Request received"]
    }

    final_state = app.invoke(initial_state)

    print("\n--- FINAL RESPONSE ---")

    if final_state["status"] == "failed":

        print(final_state["error"])

    else:

        print(final_state["response"])

    print("\n--- AGENT STATUS ---")

    print(final_state["status"])

    print("\n--- EXECUTION HISTORY ---")

    for event in final_state["history"]:

        print("-", event)