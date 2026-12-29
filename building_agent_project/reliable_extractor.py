import json
from typing import Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ConfigDict, field_validator

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define child Pydantic model
class OrderItem(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    product: str
    quantity: int | None = Field(ge=1)
    unit_price_eur: float | None = Field(ge=0)

    @field_validator("product")
    @classmethod
    def validate_product(cls, value):

        if not value.strip():
            raise ValueError("Product name cannot be empty")

        return value.strip()


# 3. Define parent Pydantic model
class Order(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    customer_name: str | None
    items: list[OrderItem] = Field(min_length=1)


# 4. Define final application result using TypedDict
class ExtractionResult(TypedDict):

    status: Literal["success", "failed"]
    attempts: int
    order: dict | None
    total_price_eur: float | None


# 5. Initialize output parser
parser = PydanticOutputParser(
    pydantic_object=Order
)

# 6. Create extraction prompt
extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract customer name and all ordered products. "
        "Extract the quantity and unit price of each product. "
        "Do not invent missing information. "
        "Use null for missing name, quantity or unit price. "
        "{format_instructions}"
    ),
    ("human", "{order}")
])

# 7. Create correction prompt
correction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Correct the invalid structured output. "
        "Use only information from the original order. "
        "Do not invent missing values. "
        "Use null for missing name, quantity or unit price. "
        "{format_instructions}"
    ),
    (
        "human",
        "Original order:\n{original_input}\n\n"
        "Invalid output:\n{invalid_output}\n\n"
        "Validation error:\n{error}"
    )
])

# 8. Create LCEL chains
extraction_chain = (
    extraction_prompt | llm | StrOutputParser()
)

correction_chain = (
    correction_prompt | llm | StrOutputParser()
)


# 9. Calculate order total
def calculate_total(order):

    if any(
        item.quantity is None
        or item.unit_price_eur is None
        for item in order.items
    ):

        return None

    total = sum(
        item.quantity * item.unit_price_eur
        for item in order.items
    )

    return round(total, 2)


# 10. Define reliable extraction workflow
def extract_order(
    original_input,
    max_retries=2,
    simulate_error=False
) -> ExtractionResult:

    # Generate initial structured output
    if simulate_error:

        raw_output = "Invalid JSON response"

    else:

        raw_output = extraction_chain.invoke({
            "order": original_input,
            "format_instructions":
                parser.get_format_instructions()
        })

    # Validate and correct output
    for attempt in range(max_retries + 1):

        try:

            order = parser.parse(raw_output)

            return {
                "status": "success",
                "attempts": attempt + 1,
                "order": order.model_dump(),
                "total_price_eur": calculate_total(order)
            }

        except OutputParserException as error:

            print(f"Validation attempt {attempt + 1} failed.")

            # Stop if retry limit reached
            if attempt == max_retries:
                break

            print("Attempting automatic correction...")

            raw_output = correction_chain.invoke({
                "original_input": original_input,
                "invalid_output": raw_output,
                "error": str(error),
                "format_instructions":
                    parser.get_format_instructions()
            })

    # Return failure if all attempts fail
    return {
        "status": "failed",
        "attempts": max_retries + 1,
        "order": None,
        "total_price_eur": None
    }


# 11. Receive user input
user_input = input("Enter your order: ")

# Enable optional error simulation
simulate_error = (
    input("Simulate invalid output? (y/n): ")
    .strip()
    .lower() == "y"
)

# 12. Execute complete workflow
result = extract_order(
    user_input,
    simulate_error=simulate_error
)

# 13. Display final structured result
print("\nFinal result:")
print(json.dumps(result, indent=4))