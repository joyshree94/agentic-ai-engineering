from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Simulated order database
orders = {
    "1001": "Shipped",
    "1002": "Delivered",
    "1003": "Processing"
}

# 3. Define order status tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve the status of an order using its order ID."""

    return orders.get(order_id, "Order not found.")

# 4. Define return policy tool
@tool
def get_return_policy() -> str:
    """Retrieve the company's return policy."""

    return "Products can be returned within 30 days of delivery."

# 5. Register available tools
tools = [
    get_order_status,
    get_return_policy
]

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

# 6. Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools)

# 7. Receive user input
question = input("Enter your question: ")

# 8. Initialize message history
messages = [
    SystemMessage(
        content=(
            "You are a professional customer support agent. "
            "Use the available tools to retrieve order status "
            "and return policy information. "
            "Never invent order information."
        )
    ),
    HumanMessage(content=question)
]

# 9. Execute agent loop
MAX_STEPS = 5

for step in range(MAX_STEPS):

    response = llm_with_tools.invoke(messages)

    messages.append(response)

    # Check whether tools are required
    if not response.tool_calls:
        print("\nFinal response:")
        print(response.content)
        break

    # Execute requested tools
    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print("\nSelected tool:", tool_name)
        print("Arguments:", tool_args)

        selected_tool = tool_map.get(tool_name)

        if selected_tool is None:
            result = "Requested tool is unavailable."
        else:
            result = selected_tool.invoke(tool_args)

        print("Tool result:", result)

        # Send tool result back to LLM
        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

else:
    print("Maximum agent steps reached.")