from typing import Literal
from typing_extensions import TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

# Define temporary working memory
class WorkingMemory(TypedDict, total=False):

    unit_price_cents: int
    total_price_cents: int
    error: str


# Define agent state
class AgentState(TypedDict):

    product: str
    quantity: int
    working_memory: WorkingMemory
    final_output: str


# Tool 1: Get product price
@tool
def get_product_price(product: str) -> int | None:
    """Retrieve a product's unit price in cents."""

    # Example product database
    products = {
        "notebook": 350,
        "pen": 120,
        "backpack": 2990
    }

    return products.get(product.lower())


# Tool 2: Calculate total price
@tool
def calculate_total(
    unit_price_cents: int,
    quantity: int
) -> int:
    """Calculate total product cost in cents."""

    return unit_price_cents * quantity


# Helper function: Format price
def format_price(cents: int) -> str:

    return f"€{cents / 100:.2f}"


# Node 1: Retrieve product price
def lookup_price(state: AgentState):

    product = state["product"]

    price = get_product_price.invoke({
        "product": product
    })

    if price is None:

        return {
            "working_memory": {
                "error": "Product not found."
            }
        }

    print(
        "\nTool 1 - Unit price:",
        format_price(price)
    )

    # Store temporary result
    return {
        "working_memory": {
            "unit_price_cents": price
        }
    }


# Route after price lookup
def route_after_lookup(
    state: AgentState
) -> Literal["calculate_total", "generate_report"]:

    if "error" in state["working_memory"]:

        return "generate_report"

    return "calculate_total"


# Node 2: Calculate total
def calculate_total_node(state: AgentState):

    working_memory = state["working_memory"]

    unit_price = working_memory["unit_price_cents"]

    quantity = state["quantity"]

    total = calculate_total.invoke({
        "unit_price_cents": unit_price,
        "quantity": quantity
    })

    print(
        "Tool 2 - Total price:",
        format_price(total)
    )

    # Update temporary memory
    return {
        "working_memory": {
            **working_memory,
            "total_price_cents": total
        }
    }


# Node 3: Generate final report
def generate_report(state: AgentState):

    working_memory = state["working_memory"]

    if "error" in working_memory:

        return {
            "final_output": working_memory["error"]
        }

    # Retrieve temporary tool results
    unit_price = working_memory["unit_price_cents"]

    total = working_memory["total_price_cents"]

    # Generate report
    report = (
        f"Product: {state['product']}\n"
        f"Quantity: {state['quantity']}\n"
        f"Unit price: {format_price(unit_price)}\n"
        f"Total price: {format_price(total)}"
    )

    print(
        "\nWorking memory before cleanup:",
        working_memory
    )

    return {"final_output": report}


# Node 4: Clear temporary memory
def clear_working_memory(state: AgentState):

    print("Clearing temporary working memory...")

    return {
        "working_memory": {}
    }


# Create workflow
builder = StateGraph(AgentState)

# Add nodes
builder.add_node(
    "lookup_price",
    lookup_price
)

builder.add_node(
    "calculate_total",
    calculate_total_node
)

builder.add_node(
    "generate_report",
    generate_report
)

builder.add_node(
    "clear_working_memory",
    clear_working_memory
)

# Add edges
builder.add_edge(START, "lookup_price")

builder.add_conditional_edges(
    "lookup_price",
    route_after_lookup
)

builder.add_edge(
    "calculate_total",
    "generate_report"
)

builder.add_edge(
    "generate_report",
    "clear_working_memory"
)

builder.add_edge(
    "clear_working_memory",
    END
)

# Compile graph
graph = builder.compile()

# Start application
print("Temporary Working Memory Agent")

print("Available products:")
print("notebook, pen, backpack")

print("Type 'exit' to quit.")

while True:

    product = input(
        "\nEnter product name: "
    ).strip().lower()

    if product == "exit":
        break

    if not product:
        continue

    # Validate product quantity
    try:

        quantity = int(
            input("Enter quantity: ")
        )

        if quantity <= 0:

            print("Quantity must be positive.")
            continue

    except ValueError:

        print("Please enter a valid integer.")
        continue

    # Execute workflow with fresh memory
    result = graph.invoke({
        "product": product,
        "quantity": quantity,
        "working_memory": {},
        "final_output": ""
    })

    print("\n--- Final Report ---")

    print(result["final_output"])

    print(
        "\nWorking memory after cleanup:",
        result["working_memory"]
    )