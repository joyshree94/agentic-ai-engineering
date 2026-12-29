from pydantic import BaseModel, Field, ConfigDict
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

# 1. Define schema
class Product(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    product: str
    quantity: int = Field(ge=1)
    price: float = Field(ge=0)


# 2. Initialize output parser
parser = PydanticOutputParser(
    pydantic_object=Product
)

# 3. Define function to parse and handle errors
def parse_response(raw_output):

    try:

        response = parser.parse(raw_output)

        print("Parsing successful!")
        print(response.model_dump_json(indent=4))

        return response

    except OutputParserException as error:

        print("Parsing failed!")
        print("Original output:", raw_output)
        print("Error:", error)

        return None


# 4. Define different test cases
test_cases = {

    "Valid output":
        '{"product": "Notebook", "quantity": 2, "price": 4.5}',

    "Invalid JSON":
        "Here is your product information.",

    "Incorrect data type":
        '{"product": "Notebook", "quantity": "two", "price": 4.5}',

    "Missing field":
        '{"product": "Notebook", "quantity": 2}',

    "Constraint violation":
        '{"product": "Notebook", "quantity": -2, "price": 4.5}',

    "Unexpected field":
        '{"product": "Notebook", "quantity": 2, "price": 4.5, "discount": 20}'
}

# 5. Execute all test cases
for test_name, raw_output in test_cases.items():

    print("\n" + "=" * 50)
    print("Test:", test_name)

    parse_response(raw_output)