from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, field_validator, ConfigDict

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 1. Define child model
class OrderItem(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    product: str = Field(
        description="Product name"
    )

    quantity: int | None = Field(
        ge=1,
        description="Number of products"
    )

    unit_price_eur: float | None = Field(
        ge=0,
        description="Price per product in euros"
    )

    # Custom validation
    @field_validator("product")
    @classmethod
    def validate_product(cls, value):

        if not value.strip():
            raise ValueError("Product name cannot be empty")

        return value.strip()


# 2. Define parent model
class Order(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    customer_name: str | None

    items: list[OrderItem] = Field(min_length=1)


# 3. Initialize output parser
parser = PydanticOutputParser(
    pydantic_object=Order
)

# 4. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract customer name and all ordered products. "
        "Extract quantities and individual unit prices in euros. "
        "Do not invent missing information. "
        "Use null for missing customer names, quantities or prices. "
        "{format_instructions}"
    ),
    ("human", "{order}")
])

# 5. Create LCEL chain
chain = prompt | llm | parser

# 6. Receive user input
user_input = input("Enter your order: ")

# 7. Generate and validate structured output
try:

    response = chain.invoke({
        "order": user_input,
        "format_instructions": parser.get_format_instructions()
    })

    print("\nValidated order:")
    print(response.model_dump_json(indent=4))

    # 8. Calculate total if all values are available
    if all(
        item.quantity is not None
        and item.unit_price_eur is not None
        for item in response.items
    ):

        total = sum(
            item.quantity * item.unit_price_eur
            for item in response.items
        )

        print(f"\nTotal order price: {total:.2f} EUR")

    else:

        print("\nTotal unavailable: missing quantity or price.")

except OutputParserException as error:

    print("Validation failed!")
    print(error)