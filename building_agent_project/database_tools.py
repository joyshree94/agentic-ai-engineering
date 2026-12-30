import sqlite3
import json

from pathlib import Path
from contextlib import closing
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

# 1. Define database location
DB_PATH = Path(__file__).resolve().with_name("inventory.db")

# 2. Initialize database
def initialize_database():

    with closing(sqlite3.connect(DB_PATH)) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                price_cents INTEGER NOT NULL,
                stock INTEGER NOT NULL
            )
        """)

        products = [
            ("P100", "Keyboard", 3000, 10),
            ("P200", "Mouse", 1500, 20),
            ("P300", "Monitor", 20000, 5)
        ]

        cursor.executemany("""
            INSERT OR IGNORE INTO products
            (product_id, name, price_cents, stock)
            VALUES (?, ?, ?, ?)
        """, products)

        connection.commit()

# 3. Define tool input schemas
class ProductInput(BaseModel):

    product_id: str = Field(
        min_length=1,
        description="Unique product ID, such as P100"
    )


class StockInput(BaseModel):

    threshold: int = Field(
        ge=0,
        le=1000,
        description="Maximum stock level to include"
    )

# 4. Create helper function
def format_product(row):

    product = dict(row)

    euros, cents = divmod(product["price_cents"], 100)

    product["price_eur"] = f"{euros}.{cents:02d}"

    return product

# 5. Create product lookup tool
@tool(args_schema=ProductInput)
def get_product(product_id: str) -> str:
    """Retrieve product details from the inventory database."""

    with closing(
        sqlite3.connect(
            DB_PATH.as_uri() + "?mode=ro",
            uri=True
        )
    ) as connection:

        connection.row_factory = sqlite3.Row

        cursor = connection.cursor()

        cursor.execute("""
            SELECT product_id, name, price_cents, stock
            FROM products
            WHERE product_id = ?
        """, (product_id.upper(),))

        result = cursor.fetchone()

        if result is None:
            return "Product not found."

        return json.dumps(
            format_product(result),
            indent=2
        )

# 6. Create low-stock lookup tool
@tool(args_schema=StockInput)
def get_low_stock(threshold: int) -> str:
    """Find products whose stock is at or below the threshold."""

    with closing(
        sqlite3.connect(
            DB_PATH.as_uri() + "?mode=ro",
            uri=True
        )
    ) as connection:

        connection.row_factory = sqlite3.Row

        cursor = connection.cursor()

        cursor.execute("""
            SELECT product_id, name, price_cents, stock
            FROM products
            WHERE stock <= ?
            ORDER BY stock, product_id
        """, (threshold,))

        rows = cursor.fetchall()

        return json.dumps(
            [format_product(row) for row in rows],
            indent=2
        )

# 7. Initialize the AI agent
def main():

    initialize_database()

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[
            get_product,
            get_low_stock
        ],
        system_prompt=(
            "You are a product inventory assistant. "
            "Use the database tools to retrieve product "
            "information and identify low-stock products. "
            "Use price_eur when presenting prices. "
            "Never invent inventory information. "
            "Do not claim to have modified the database."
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

# 8. Run application
if __name__ == "__main__":
    main()