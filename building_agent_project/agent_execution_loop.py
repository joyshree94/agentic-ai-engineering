from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Create mock databases
customers = {
    "C001": "102",
    "C002": "103",
    "C003": "101"
}

orders = {
    "101": "Delivered",
    "102": "Shipped",
    "103": "Processing"
}

# 3. Define customer lookup tool
@tool
def get_customer_order(customer_id: str) -> str:
    """Retrieve the latest order ID for a customer."""

    return customers.get(customer_id, "Customer not found")


# 4. Define order status tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve the current status of an order."""

    return orders.get(order_id, "Order not found")


# 5. Register tools
tools = [
    get_customer_order,
    get_order_status
]

tools_by_name = {
    tool.name: tool for tool in tools
}

# 6. Bind tools to LLM
llm_with_tools = llm.bind_tools(tools)

# 7. Receive user input
question = input("Enter your question: ")

# 8. Initialize message history
messages = [
    SystemMessage(
        content="You are a customer service assistant. "
                "Use tools when needed to answer questions. "
                "Do not invent customer or order information."
    ),
    HumanMessage(content=question)
]

# 9. Set maximum execution steps
max_steps = 5

# 10. Execute agent loop
for step in range(max_steps):

    print(f"\n--- Agent Step {step + 1} ---")

    response = llm_with_tools.invoke(messages)

    messages.append(response)

    # Stop when no more tools are requested
    if not response.tool_calls:

        print("\nFinal response:")
        print(response.content)

        break

    # Execute requested tools
    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]

        print("Selected tool:", tool_name)
        print("Arguments:", tool_call["args"])

        selected_tool = tools_by_name[tool_name]

        tool_result = selected_tool.invoke(tool_call)

        print("Observation:", tool_result.content)

        # Add tool result to message history
        messages.append(tool_result)

else:

    print("\nMaximum execution steps reached.")