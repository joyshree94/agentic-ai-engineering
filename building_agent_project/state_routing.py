import operator

from dotenv import load_dotenv

from typing import Annotated, Literal

from typing_extensions import TypedDict, NotRequired

from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.types import Command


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


# 4. Define structured routing schema
class RouteDecision(BaseModel):

    category: Category = Field(
        description="The category of the user request."
    )

    reason: str = Field(
        description="A brief explanation of the category."
    )


# 5. Define shared graph state
class GraphState(TypedDict):

    user_input: str

    status: str

    history: Annotated[
        list[str],
        operator.add
    ]

    category: NotRequired[str]

    routing_reason: NotRequired[str]

    response: NotRequired[str]

    error: NotRequired[str]


# 6. Define classification prompt
classification_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        Classify the user request into one category:

        explanation:
        Questions about concepts or technical topics.

        coding:
        Requests to generate, explain or debug code.

        general:
        Greetings and general conversations.

        Only classify the request.
        Do not answer the question.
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

    |

    llm.with_structured_output(RouteDecision)

)


# 8. Define specialist response prompt
response_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        "{instruction}"
    ),

    (
        "human",
        "{question}"
    )

])


response_chain = (

    response_prompt

    |

    llm

    |

    StrOutputParser()

)


# 9. Classify request and route using Command
def classify_request(

    state: GraphState

) -> Command[Literal[

    "explanation_node",

    "coding_node",

    "general_node",

    "reject_node"

]]:


    print("--- CLASSIFYING REQUEST ---")


    # Validate user input
    if not state["user_input"].strip():

        return Command(

            update={

                "status": "failed",

                "error": "Input cannot be empty.",

                "history": ["Input validation failed"]

            },

            goto="reject_node"

        )


    # Generate structured routing decision
    decision = classification_chain.invoke({

        "question": state["user_input"]

    })


    destinations = {

        "explanation": "explanation_node",

        "coding": "coding_node",

        "general": "general_node"

    }


    destination = destinations[decision.category]


    return Command(

        update={

            "category": decision.category,

            "routing_reason": decision.reason,

            "status": "routed",

            "history": [

                f"Request classified as {decision.category}",

                f"Routed to {destination}"

            ]

        },

        goto=destination

    )


# 10. Define explanation node
def explanation_node(state: GraphState):

    print("--- EXPLANATION NODE ---")


    response = response_chain.invoke({

        "instruction": (

            "You are an Agentic AI teacher. "

            "Explain technical concepts clearly "

            "with simple examples."

        ),

        "question": state["user_input"]

    })


    return {

        "response": response,

        "status": "completed",

        "history": [
            "Explanation generated"
        ]

    }


# 11. Define coding node
def coding_node(state: GraphState):

    print("--- CODING NODE ---")


    response = response_chain.invoke({

        "instruction": (

            "You are a Python programming assistant. "

            "Provide clear and correct Python examples."

        ),

        "question": state["user_input"]

    })


    return {

        "response": response,

        "status": "completed",

        "history": [
            "Coding response generated"
        ]

    }


# 12. Define general node
def general_node(state: GraphState):

    print("--- GENERAL NODE ---")


    response = response_chain.invoke({

        "instruction": (

            "You are a helpful general assistant. "

            "Respond naturally and concisely."

        ),

        "question": state["user_input"]

    })


    return {

        "response": response,

        "status": "completed",

        "history": [
            "General response generated"
        ]

    }


# 13. Define rejection node
def reject_node(state: GraphState):

    print("--- REQUEST REJECTED ---")


    return {

        "response": "",

        "status": "failed",

        "history": [
            "Request rejected"
        ]

    }


# 14. Create workflow
workflow = StateGraph(GraphState)


# 15. Register nodes
workflow.add_node(

    "classify_request",

    classify_request

)

workflow.add_node(

    "explanation_node",

    explanation_node

)

workflow.add_node(

    "coding_node",

    coding_node

)

workflow.add_node(

    "general_node",

    general_node

)

workflow.add_node(

    "reject_node",

    reject_node

)


# 16. Define starting edge
workflow.add_edge(

    START,

    "classify_request"

)


# 17. Connect specialist nodes to END
workflow.add_edge(

    "explanation_node",

    END

)

workflow.add_edge(

    "coding_node",

    END

)

workflow.add_edge(

    "general_node",

    END

)

workflow.add_edge(

    "reject_node",

    END

)


# 18. Compile workflow
app = workflow.compile()


# 19. Execute application
if __name__ == "__main__":

    user_input = input("Enter your request: ")


    initial_state = {

        "user_input": user_input,

        "status": "received",

        "history": [
            "Request received"
        ]

    }


    result = app.invoke(initial_state)


    print("\n--- FINAL RESPONSE ---")


    if result["status"] == "failed":

        print(result["error"])

    else:

        print(result["response"])


    print("\n--- AGENT STATE ---")

    print("Status:", result["status"])

    print(

        "Category:",

        result.get("category", "Not classified")

    )

    print(

        "Routing reason:",

        result.get("routing_reason", "")

    )


    print("\n--- EXECUTION HISTORY ---")


    for event in result["history"]:

        print("-", event)