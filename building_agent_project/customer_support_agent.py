from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from uuid import uuid4

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Create mock database
orders = {
    "101": {
        "status": "Delivered",
        "delivery": "Already delivered"
    },
    "102": {
        "status": "Shipped",
        "delivery": "Within 2 business days"
    },
    "103": {
        "status": "Processing",
        "delivery": "Within 5 business days"
    }
}

# 3. Define structured output schema
class SupportResponse(BaseModel):

    answer: str = Field(
        description="Response to the customer's question"
    )

    needs_human_support: bool = Field(
        description="Whether human support is required"
    )

    reason: str = Field(
        description="Reason for escalation, or empty string"
    )


# 4. Create customer support agent
def create_support_agent(order_id):

    # Order status tool
    @tool
    def get_order_status() -> str:
        """Retrieve the status of the selected order."""

        return orders[order_id]["status"]

    # Delivery estimate tool
    @tool
    def get_delivery_estimate() -> str:
        """Retrieve the estimated delivery of the selected order."""

        return orders[order_id]["delivery"]

    # Return policy tool
    @tool
    def get_return_policy() -> str:
        """Retrieve the company's return policy."""

        return "Customers can return products within 30 days."

    # Collect tools
    tools = [
        get_order_status,
        get_delivery_estimate,
        get_return_policy
    ]

    # Initialize conversation memory
    memory = InMemorySaver()

    # Create agent
    return create_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        response_format=ToolStrategy(SupportResponse),
        system_prompt=(
            "You are a professional customer support agent. "
            "Use available tools to retrieve information. "
            "Remember previous conversation details. "
            "Never invent order information. "
            "For cancellations, refunds or unsupported tasks, "
            "recommend human support. "
            "Set needs_human_support to True in such cases. "
            "Do not claim that a human has been contacted."
        )
    )


# 5. Main application
def main():

    order_id = input("Enter your order ID: ").strip()

    # Validate order ID
    if order_id not in orders:

        print("Invalid order ID.")

        return

    # Initialize agent
    agent = create_support_agent(order_id)

    # Configure conversation session
    config = {
        "configurable": {
            "thread_id": str(uuid4())
        },
        "recursion_limit": 15
    }

    print("\nCustomer Support Agent is ready.")
    print("Type 'exit' to quit.\n")

    # 6. Continuous conversation
    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Thank you for contacting us.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            # 7. Execute agent
            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                },
                config=config
            )

            # 8. Extract structured response
            response = result.get("structured_response")

            if response is None:
                print("No structured response was returned.")
                continue

            # 9. Display JSON output
            print("\nJSON Response:")
            print(response.model_dump_json(indent=2))

            # 10. Recommend human support
            if response.needs_human_support:

                print("\nHuman support recommended.")
                print("Reason:", response.reason)

        except GraphRecursionError:

            print("Execution limit reached.")
            print("Please contact customer support.")
            break

        except Exception as error:

            print("Agent execution failed:", type(error).__name__)
            break


# 11. Start application
if __name__ == "__main__":

    main()