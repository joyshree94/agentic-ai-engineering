from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Create mock databases
orders = {
    "101": "Delivered",
    "102": "Shipped",
    "103": "Processing"
}

delivery_estimates = {
    "101": "Already delivered",
    "102": "Within 2 business days",
    "103": "Within 5 business days"
}

# 3. Define order status tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve the current status of an order."""

    return orders.get(order_id, "Order not found")


# 4. Define delivery estimate tool
@tool
def get_delivery_estimate(order_id: str) -> str:
    """Retrieve the estimated delivery time of an order."""

    return delivery_estimates.get(
        order_id, "Delivery information unavailable"
    )


# 5. Define return policy tool
@tool
def get_return_policy() -> str:
    """Retrieve the company's return policy."""

    return "Customers can return products within 30 days."


# 6. Collect available tools
tools = [
    get_order_status,
    get_delivery_estimate,
    get_return_policy
]

# 7. Create AI agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a professional customer service assistant. "
        "Select the appropriate tools based on the user's request. "
        "Use multiple tools when necessary. "
        "Do not invent order information."
    )
)

# 8. Receive user input
question = input("Enter your question: ")

# 9. Execute agent
result = agent.invoke({
    "messages": [
        {"role": "user", "content": question}
    ]
})

# 10. Display tool execution details
for message in result["messages"]:

    if isinstance(message, AIMessage):

        for tool_call in message.tool_calls:

            print("\nTool called:", tool_call["name"])
            print("Arguments:", tool_call["args"])

    elif isinstance(message, ToolMessage):

        print("Tool result:", message.content)

# 11. Display final response
print("\nFinal response:")
print(result["messages"][-1].content)