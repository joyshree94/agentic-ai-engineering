import sqlite3
import json

from pathlib import Path
from contextlib import closing
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

load_dotenv()

# 1. Define database location
DB_PATH = Path(__file__).resolve().with_name(
    "action_inventory.db"
)

# 2. Initialize simulated inventory database
def initialize_database():

    with closing(sqlite3.connect(DB_PATH)) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                stock INTEGER NOT NULL
                    CHECK(stock BETWEEN 0 AND 1000)
            )
        """)

        products = [
            ("P100", "Keyboard", 10),
            ("P200", "Mouse", 20),
            ("P300", "Monitor", 5)
        ]

        cursor.executemany("""
            INSERT OR IGNORE INTO products
            (product_id, name, stock)
            VALUES (?, ?, ?)
        """, products)

        connection.commit()

# 3. Define structured action proposal
class ActionProposal(BaseModel):

    action: Literal[
        "update_stock", "no_action"
    ]

    product_id: str | None = None

    new_stock: int | None = Field(
        default=None,
        ge=0,
        le=1000
    )

    explanation: str

# 4. Read actual product information
def read_product(product_id):

    with closing(
        sqlite3.connect(
            DB_PATH.as_uri() + "?mode=ro",
            uri=True
        )
    ) as connection:

        connection.row_factory = sqlite3.Row

        cursor = connection.cursor()

        cursor.execute("""
            SELECT product_id, name, stock
            FROM products
            WHERE product_id = ?
        """, (product_id.upper(),))

        result = cursor.fetchone()

        return dict(result) if result else None

# 5. Define read-only agent tool
@tool
def get_product(product_id: str) -> str:
    """Retrieve product name and current stock by product ID."""

    product = read_product(product_id)

    if product is None:
        return "Product not found."

    return json.dumps(product)

# 6. Define action input schema
class StockChangeInput(BaseModel):

    product_id: str

    expected_stock: int = Field(
        ge=0,
        le=1000
    )

    new_stock: int = Field(
        ge=0,
        le=1000
    )

# 7. Define database action tool
@tool(args_schema=StockChangeInput)
def apply_stock_update(
    product_id: str,
    expected_stock: int,
    new_stock: int
) -> str:
    """Update stock after explicit human approval."""

    with closing(sqlite3.connect(DB_PATH)) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            UPDATE products
            SET stock = ?
            WHERE product_id = ?
            AND stock = ?
        """, (
            new_stock,
            product_id.upper(),
            expected_stock
        ))

        # Check whether the expected record was updated
        if cursor.rowcount != 1:

            connection.rollback()

            return "Stock changed or product missing. No update performed."

        connection.commit()

        return json.dumps({
            "status": "success",
            "product_id": product_id,
            "previous_stock": expected_stock,
            "new_stock": new_stock
        })

# 8. Initialize agent
def main():

    initialize_database()

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.3
    )

    # Only the read-only tool is given to the AI agent
    agent = create_agent(
        model=llm,
        tools=[get_product],
        response_format=ToolStrategy(ActionProposal),
        system_prompt=(
            "You are an inventory management assistant. "
            "Generate a stock update proposal only when "
            "the user explicitly requests a specific update. "
            "Known IDs: P100 Keyboard, P200 Mouse, P300 Monitor. "
            "If required information is missing, "
            "return no_action and explain what is needed. "
            "Never claim that the database has been updated."
        )
    )

    request = input("Enter your inventory request: ").strip()

    if not request:
        print("Request cannot be empty.")
        return

    # 9. Generate proposed action
    response = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": request}
            ]
        },
        config={"recursion_limit": 15}
    )

    proposal = response.get("structured_response")

    # 10. Validate proposed action
    if proposal is None:
        print("No valid action proposal was generated.")
        return

    if proposal.action != "update_stock":
        print(proposal.explanation)
        return

    if proposal.product_id is None or proposal.new_stock is None:
        print("Incomplete action proposal.")
        return

    # 11. Retrieve actual product record
    product = read_product(proposal.product_id)

    if product is None:
        print("Product not found.")
        return

    if product["stock"] == proposal.new_stock:
        print("Stock is already set to the requested value.")
        return

    # 12. Display proposed action
    print("\n--- PROPOSED ACTION ---")
    print("Action: Update stock")
    print("Product ID:", product["product_id"])
    print("Product:", product["name"])
    print("Current stock:", product["stock"])
    print("New stock:", proposal.new_stock)

    # 13. Request human approval
    approval = input(
        "\nType APPROVE to execute this update: "
    ).strip()

    # 14. Execute only after explicit approval
    if approval == "APPROVE":

        result = apply_stock_update.invoke({
            "product_id": product["product_id"],
            "expected_stock": product["stock"],
            "new_stock": proposal.new_stock
        })

        print("\n--- ACTION RESULT ---")
        print(result)

    else:

        print("\nAction cancelled. Database unchanged.")

# 15. Run application
if __name__ == "__main__":
    main()