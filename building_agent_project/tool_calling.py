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

# 2. Create a mock database
orders = {
    "101": "Delivered",
    "102": "Shipped",
    "103": "Processing"
}

# 3. Define tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve the status of an order using its order ID."""

    return orders.get(order_id, "Order not found")

# 4. Bind tool to LLM
llm_with_tools = llm.bind_tools([get_order_status])

# 5. Receive user input
question = input("Enter your question: ")

# 6. Create message history
messages = [
    SystemMessage(
        content="You are a customer service assistant. "
                "Use the tool to retrieve order status."
    ),
    HumanMessage(content=question)
]

# 7. Let the LLM decide whether to call a tool
response = llm_with_tools.invoke(messages)

# Save the AI message
messages.append(response)

# 8. Display requested tool calls
print("\nTool calls:")
print(response.tool_calls)

# 9. Execute requested tools
if response.tool_calls:

    for tool_call in response.tool_calls:

        tool_result = get_order_status.invoke(tool_call)

        print("\nTool result:")
        print(tool_result.content)

        # Save tool result in message history
        messages.append(tool_result)

    # 10. Generate final response using tool results
    final_response = llm.invoke(messages)

    print("\nFinal response:")
    print(final_response.content)

else:

    print("\nFinal response:")
    print(response.content)