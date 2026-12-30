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

# Reuse reliable weather tool from Step 4
from reliable_tools import get_reliable_weather

load_dotenv()

# ==========================================
# 1. DATABASE INITIALIZATION
# ==========================================

DB_PATH = Path(__file__).resolve().with_name(
    "tool_inventory.db"
)

def initialize_database():

    with closing(sqlite3.connect(DB_PATH)) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                price_cents INTEGER NOT NULL
                    CHECK(price_cents >= 0),
                stock INTEGER NOT NULL
                    CHECK(stock BETWEEN 0 AND 1000)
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

# ==========================================
# 2. INPUT SCHEMAS
# ==========================================

class ProductInput(BaseModel):

    product_id: str = Field(
        description="Unique product ID"
    )


class QuoteInput(BaseModel):

    product_id: str

    quantity: int = Field(
        ge=1,
        le=100
    )


class StockInput(BaseModel):

    threshold: int = Field(
        ge=0,
        le=1000
    )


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

# ==========================================
# 3. STRUCTURED AGENT DECISION
# ==========================================

class AgentDecision(BaseModel):

    action: Literal[
        "respond", "update_stock"
    ]

    message: str

    product_id: str | None = None

    new_stock: int | None = Field(
        default=None,
        ge=0,
        le=1000
    )

# ==========================================
# 4. DATABASE HELPER FUNCTIONS
# ==========================================

def query_database(query, parameters):

    with closing(
        sqlite3.connect(
            DB_PATH.as_uri() + "?mode=ro",
            uri=True
        )
    ) as connection:

        connection.row_factory = sqlite3.Row

        cursor = connection.cursor()

        cursor.execute(query, parameters)

        return [
            dict(row)
            for row in cursor.fetchall()
        ]


def read_product(product_id):

    rows = query_database("""
        SELECT product_id, name, price_cents, stock
        FROM products
        WHERE product_id = ?
    """, (product_id.upper(),))

    return rows[0] if rows else None


def format_price(cents):

    euros, remainder = divmod(cents, 100)

    return f"{euros}.{remainder:02d}"

# Standardized error response
def error_result(message):

    return json.dumps({
        "ok": False,
        "message": message
    })

# ==========================================
# 5. PRODUCT LOOKUP TOOL
# ==========================================

@tool(args_schema=ProductInput)
def get_product(product_id: str) -> str:
    """Retrieve product information and current stock."""

    try:

        product = read_product(product_id)

        if product is None:
            return error_result("Product not found.")

        product["price_eur"] = format_price(
            product["price_cents"]
        )

        return json.dumps({
            "ok": True,
            "product": product
        })

    except sqlite3.Error:

        return error_result("Database lookup failed.")

# ==========================================
# 6. QUOTATION TOOL
# ==========================================

@tool(args_schema=QuoteInput)
def calculate_quote(product_id: str, quantity: int) -> str:
    """Calculate total cost for an available product quantity."""

    try:

        product = read_product(product_id)

        if product is None:
            return error_result("Product not found.")

        if quantity > product["stock"]:
            return error_result("Insufficient stock.")

        total_cents = product["price_cents"] * quantity

        return json.dumps({
            "ok": True,
            "product": product["name"],
            "quantity": quantity,
            "unit_price_eur": format_price(
                product["price_cents"]
            ),
            "total_eur": format_price(total_cents),
            "currency": "EUR"
        })

    except sqlite3.Error:

        return error_result("Unable to calculate quotation.")

# ==========================================
# 7. LOW-STOCK DATABASE TOOL
# ==========================================

@tool(args_schema=StockInput)
def get_low_stock(threshold: int) -> str:
    """Retrieve products at or below a specified stock level."""

    try:

        products = query_database("""
            SELECT product_id, name, price_cents, stock
            FROM products
            WHERE stock <= ?
            ORDER BY stock, product_id
        """, (threshold,))

        return json.dumps({
            "ok": True,
            "products": products
        })

    except sqlite3.Error:

        return error_result("Unable to retrieve stock information.")

# ==========================================
# 8. SAFE DATABASE ACTION TOOL
# ==========================================

@tool(args_schema=StockChangeInput)
def apply_stock_update(
    product_id: str,
    expected_stock: int,
    new_stock: int
) -> str:
    """Update stock after explicit human approval."""

    try:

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

            if cursor.rowcount != 1:

                connection.rollback()

                return error_result(
                    "Stock changed or product missing. "
                    "No update performed."
                )

            connection.commit()

            return json.dumps({
                "ok": True,
                "product_id": product_id,
                "previous_stock": expected_stock,
                "new_stock": new_stock
            })

    except sqlite3.Error:

        return error_result("Database update failed.")

# ==========================================
# 9. TOOL VALIDATION ERROR HANDLING
# ==========================================

for selected_tool in [
    get_product,
    calculate_quote,
    get_low_stock,
    apply_stock_update
]:

    selected_tool.handle_validation_error = error_result(
        "Invalid tool arguments."
    )

# ==========================================
# 10. INITIALIZE AI AGENT
# ==========================================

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
            calculate_quote,
            get_low_stock,
            get_reliable_weather
        ],
        response_format=ToolStrategy(AgentDecision),
        system_prompt=(
            "You are an inventory and information assistant. "
            "Use the available tools to retrieve product "
            "information, calculate quotations and obtain "
            "current weather information. "
            "Product IDs: P100 Keyboard, P200 Mouse, P300 Monitor. "
            "Supported weather cities: Berlin, Weimar, "
            "Dhaka and London. "
            "Never invent facts. If a tool reports failure, "
            "explain the failure without repeatedly retrying. "
            "For an explicit stock update request, generate "
            "an update_stock proposal. Otherwise respond normally. "
            "Do not claim an update has already occurred."
        )
    )

    # ======================================
    # 11. RECEIVE USER REQUEST
    # ======================================

    question = input("Enter your request: ").strip()

    if not question:

        print("Request cannot be empty.")
        return

    response = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 20}
    )

    decision = response.get("structured_response")

    if decision is None:

        print("No valid response was generated.")
        return

    # ======================================
    # 12. HANDLE INFORMATION REQUEST
    # ======================================

    if decision.action == "respond":

        print("\n--- FINAL RESPONSE ---")
        print(decision.message)

        return

    # ======================================
    # 13. VALIDATE ACTION PROPOSAL
    # ======================================

    if decision.product_id is None or decision.new_stock is None:

        print("Incomplete stock update proposal.")
        return

    product = read_product(decision.product_id)

    if product is None:

        print("Product not found.")
        return

    if product["stock"] == decision.new_stock:

        print("Stock is already set to the requested value.")
        return

    # ======================================
    # 14. DISPLAY ACTION PREVIEW
    # ======================================

    print("\n--- PROPOSED ACTION ---")
    print("Product ID:", product["product_id"])
    print("Product:", product["name"])
    print("Current stock:", product["stock"])
    print("New stock:", decision.new_stock)

    # ======================================
    # 15. HUMAN APPROVAL
    # ======================================

    approval = input(
        "\nType APPROVE to execute this update: "
    ).strip()

    if approval == "APPROVE":

        result = apply_stock_update.invoke({
            "product_id": product["product_id"],
            "expected_stock": product["stock"],
            "new_stock": decision.new_stock
        })

        print("\n--- ACTION RESULT ---")
        print(result)

    else:

        print("\nAction cancelled. Database unchanged.")

# ==========================================
# 16. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    try:
        main()

    except sqlite3.Error:
        print("An error occurred while accessing the database.")