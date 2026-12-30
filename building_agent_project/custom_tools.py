import json

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

# 1. Simulated product database
products = {
    "P100": {
        "name": "Keyboard",
        "unit_price": 30,
        "stock": 10
    },
    "P200": {
        "name": "Mouse",
        "unit_price": 15,
        "stock": 20
    },
    "P300": {
        "name": "Monitor",
        "unit_price": 200,
        "stock": 5
    }
}

# 2. Define product lookup schema
class ProductInput(BaseModel):

    product_id: str = Field(
        description="Unique product ID, such as P100"
    )

# 3. Define quotation schema
class QuoteInput(BaseModel):

    product_id: str = Field(
        description="Unique product ID"
    )

    quantity: int = Field(
        ge=1,
        le=100,
        description="Requested quantity between 1 and 100"
    )

# 4. Define product lookup tool
@tool(args_schema=ProductInput)
def get_product(product_id: str) -> str:
    """Retrieve product name, price and available stock."""

    product = products.get(product_id.upper())

    if product is None:
        return "Product not found."

    return json.dumps(product)

# 5. Define quotation tool
@tool(args_schema=QuoteInput)
def calculate_quote(product_id: str, quantity: int) -> str:
    """Calculate the total price for an available product quantity."""

    product = products.get(product_id.upper())

    if product is None:
        return "Product not found."

    if quantity > product["stock"]:
        return "Insufficient stock."

    total = product["unit_price"] * quantity

    return json.dumps({
        "product": product["name"],
        "quantity": quantity,
        "unit_price": product["unit_price"],
        "total": total,
        "currency": "EUR"
    })

# 6. Initialize and execute agent
def main():

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[
            get_product,
            calculate_quote
        ],
        system_prompt=(
            "You are a product inventory assistant. "
            "Use the available tools to retrieve product "
            "information and calculate quotations. "
            "Do not invent prices or available stock. "
            "Do not claim that a purchase has been completed."
        )
    )

    question = input("Enter your question: ").strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    response = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 15}
    )

    print("\n--- FINAL RESPONSE ---")
    print(response["messages"][-1].content)

# 7. Run application
if __name__ == "__main__":
    main()