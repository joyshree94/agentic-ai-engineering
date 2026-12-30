from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Create a mock order database
orders = {
    "101": "Delivered",
    "102": "Shipped",
    "103": "Processing"
}

# 3. Define a tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve the status of an order using its order ID."""

    print("Order status tool called.")

    return orders.get(order_id, "Order not found")

# 4. Create an agent
agent = create_agent(
    model=llm,
    tools=[get_order_status],
    system_prompt=(
        "You are a customer service assistant. "
        "Use the available tool to check order status. "
        "Do not invent order information."
    )
)

# 5. Receive user input
question = input("Enter your question: ")

# 6. Basic LLM response
response = llm.invoke(question)

print("\nBasic LLM response:")
print(response.content)

# 7. Agent response
result = agent.invoke({
    "messages": [
        {"role": "user", "content": question}
    ]
})

print("\nAgent response:")
print(result["messages"][-1].content)