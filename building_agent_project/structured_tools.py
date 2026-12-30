from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError


# 1. Existing Python functions
def calculate_delivery_cost(
    distance_km: float,
    weight_kg: float
) -> float:

    base_fee = 5
    distance_charge = distance_km * 0.50
    weight_charge = weight_kg * 2

    total = base_fee + distance_charge + weight_charge

    return round(total, 2)


def celsius_to_fahrenheit(celsius: float) -> float:

    return round((celsius * 9 / 5) + 32, 2)


# 2. Define a custom input schema
class DeliveryInput(BaseModel):

    distance_km: float = Field(
        gt=0,
        description="Delivery distance in kilometres"
    )

    weight_kg: float = Field(
        gt=0,
        le=50,
        description="Package weight in kilograms, up to 50 kg"
    )


# 3. Convert the delivery function into a tool
delivery_tool = StructuredTool.from_function(
    func=calculate_delivery_cost,
    name="calculate_delivery_cost",
    description="Calculate delivery charges based on distance and package weight.",
    args_schema=DeliveryInput
)


# 4. Convert temperature function into a tool
temperature_tool = StructuredTool.from_function(
    func=celsius_to_fahrenheit,
    name="convert_temperature",
    description="Convert a Celsius temperature into Fahrenheit."
)


# 5. Test the original functions and tools
if __name__ == "__main__":

    print("--- NORMAL PYTHON FUNCTION ---")

    print(calculate_delivery_cost(10, 5))

    print("\n--- STRUCTURED TOOL ---")

    result = delivery_tool.invoke({
        "distance_km": 10,
        "weight_kg": 5
    })

    print("Delivery cost:", result)

    print("\n--- TEMPERATURE TOOL ---")

    result = temperature_tool.invoke({
        "celsius": 25
    })

    print("Temperature in Fahrenheit:", result)

    print("\n--- TOOL METADATA ---")

    print("Name:", delivery_tool.name)
    print("Description:", delivery_tool.description)
    print("Arguments:", delivery_tool.args)

    print("\n--- INVALID INPUT ---")

    try:
        delivery_tool.invoke({
            "distance_km": 10,
            "weight_kg": 60
        })

    except ValidationError as error:
        print("Validation error:", error)