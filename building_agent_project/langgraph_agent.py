from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Create mock database
orders = {
    "101": "Delivered",
    "102": "Shipped",
    "103": "Processing"
}

# 3. Define tool
@tool
def get_order_status(order_id: str) -> str:
    """Retrieve the current status of an order."""

    return orders.get(order_id, "Order not found")

# 4. Register tools
tools = [get_order_status]

llm_with_tools = llm.bind_tools(tools)

# 5. Define assistant node
def assistant(state: MessagesState):

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {"messages": [response]}

# 6. Define conditional routing
def should_continue(state: MessagesState):

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return "finish"

# 7. Initialize graph
builder = StateGraph(MessagesState)

# 8. Add nodes
builder.add_node("assistant", assistant)

builder.add_node("tools", ToolNode(tools))

# 9. Add starting edge
builder.add_edge(START, "assistant")

# 10. Add conditional edges
builder.add_conditional_edges(
    "assistant",
    should_continue,
    {
        "tools": "tools",
        "finish": END
    }
)

# 11. Create execution loop
builder.add_edge("tools", "assistant")

# 12. Compile graph
agent = builder.compile()

# 13. Receive user input
question = input("Enter your question: ")

# 14. Execute graph
result = agent.invoke(
    {
        "messages": [
            SystemMessage(
                content="You are a customer service assistant. "
                        "Use the tool when checking order status."
            ),
            HumanMessage(content=question)
        ]
    },
    config={"recursion_limit": 15}
)

# 15. Display execution history
for message in result["messages"]:

    message.pretty_print()

# 16. Display final response
print("\nFinal response:")
print(result["messages"][-1].content)