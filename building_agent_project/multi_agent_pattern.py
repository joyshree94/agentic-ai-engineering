from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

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

# 3. Define order lookup tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve order status using an order ID."""

    return orders.get(order_id, "Order not found.")

# 4. Define return policy tool
@tool
def get_return_policy() -> str:
    """Retrieve the company's return policy."""

    return "Products can be returned within 30 days of delivery."

# 5. Create Order Agent
order_agent = create_agent(
    model=llm,
    tools=[get_order_status],
    system_prompt=(
        "You are an order management specialist. "
        "Use the order lookup tool to retrieve order status. "
        "Never invent order information."
    )
)

# 6. Create Policy Agent
policy_agent = create_agent(
    model=llm,
    tools=[get_return_policy],
    system_prompt=(
        "You are a company policy specialist. "
        "Use the return policy tool to answer policy questions. "
        "Do not guarantee return eligibility "
        "without sufficient information."
    )
)

# 7. Make Order Agent available as a tool
@tool
def ask_order_agent(question: str) -> str:
    """Delegate order status questions to the order specialist."""

    print("\n--- ORDER AGENT ACTIVATED ---")

    result = order_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 12}
    )

    answer = str(result["messages"][-1].content)

    print(answer)

    return answer

# 8. Make Policy Agent available as a tool
@tool
def ask_policy_agent(question: str) -> str:
    """Delegate return policy questions to the policy specialist."""

    print("\n--- POLICY AGENT ACTIVATED ---")

    result = policy_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 12}
    )

    answer = str(result["messages"][-1].content)

    print(answer)

    return answer

# 9. Create Supervisor Agent
supervisor_agent = create_agent(
    model=llm,
    tools=[
        ask_order_agent,
        ask_policy_agent
    ],
    system_prompt=(
        "You are a customer support supervisor. "
        "Delegate questions to the appropriate specialist. "
        "If the customer asks about both order status and "
        "return policy, consult both agents. "
        "Combine their findings into one professional response. "
        "Never invent information or claim a return is approved."
    )
)

# 10. Receive user input
question = input("Enter your question: ").strip()

if not question:
    raise ValueError("Question cannot be empty.")

# 11. Execute multi-agent workflow
response = supervisor_agent.invoke(
    {
        "messages": [
            {"role": "user", "content": question}
        ]
    },
    config={"recursion_limit": 20}
)

# 12. Display final response
print("\n--- FINAL SUPERVISOR RESPONSE ---")

print(response["messages"][-1].content)