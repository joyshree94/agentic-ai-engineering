from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.errors import GraphRecursionError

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

# 3. Define input validation
def validate_input(order_id, question):

    if not order_id.isdigit():
        return False

    if order_id not in orders:
        return False

    if not question.strip():
        return False

    return True


# 4. Create controlled agent
def create_order_agent(order_id):

    @tool
    def get_order_status() -> str:
        """Retrieve the status of the selected order."""

        return orders[order_id]["status"]

    @tool
    def get_delivery_estimate() -> str:
        """Retrieve the delivery estimate of the selected order."""

        return orders[order_id]["delivery"]

    return create_agent(
        model=llm,
        tools=[
            get_order_status,
            get_delivery_estimate
        ],
        system_prompt=(
            "You are a customer service assistant. "
            "Use tools to retrieve order information. "
            "Do not invent information. "
            "You can only check order status and delivery. "
            "For cancellations, refunds or unsupported tasks, "
            "advise the customer to contact human support."
        )
    )


# 5. Receive user input
order_id = input("Enter order ID: ").strip()

question = input("Enter your question: ").strip()

# 6. Validate request before executing agent
if not validate_input(order_id, question):

    print("Invalid request. Check your order ID and question.")

else:

    # 7. Create agent for the validated order
    agent = create_order_agent(order_id)

    try:

        # 8. Execute controlled agent
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            },
            config={"recursion_limit": 15}
        )

        # 9. Return final response
        print("\nFinal response:")
        print(result["messages"][-1].content)

    except GraphRecursionError:

        print(
            "Execution limit reached. "
            "Please contact customer support."
        )