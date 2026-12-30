import json

from pydantic import BaseModel, Field, ValidationError
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool

from function_tools import multiply


# 1. Define a custom input schema
class DiscountInput(BaseModel):

    price: float = Field(
        gt=0,
        description="Original product price in euros"
    )

    discount_percent: float = Field(
        ge=0,
        le=100,
        description="Discount percentage between 0 and 100"
    )


# 2. Create a tool with a custom schema
@tool(args_schema=DiscountInput)
def calculate_discount(
    price: float,
    discount_percent: float
) -> float:
    """Calculate the final product price after applying a discount."""

    discount = price * discount_percent / 100

    return round(price - discount, 2)


# 3. Inspect tool metadata
def inspect_tool(selected_tool):

    print("\n--- TOOL METADATA ---")

    print("Name:", selected_tool.name)
    print("Description:", selected_tool.description)

    print("\nInput schema:")

    schema = selected_tool.get_input_schema().model_json_schema()

    print(json.dumps(schema, indent=4))

    print("\nOpenAI tool definition:")

    print(
        json.dumps(
            convert_to_openai_tool(selected_tool),
            indent=4
        )
    )


# 4. Test tools
if __name__ == "__main__":

    inspect_tool(multiply)

    inspect_tool(calculate_discount)

    print("\n--- VALID INPUT ---")

    result = calculate_discount.invoke({
        "price": 100,
        "discount_percent": 20
    })

    print("Final price:", result)

    print("\n--- INVALID INPUT ---")

    try:
        calculate_discount.invoke({
            "price": 100,
            "discount_percent": 120
        })

    except ValidationError as error:
        print("Validation error:", error)