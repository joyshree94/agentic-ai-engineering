import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from typing_extensions import TypedDict

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Define TypedDict schema
class OrderInfo(TypedDict):
    product: str | None
    quantity: int | None
    unit_price_eur: float | None

# Create structured LLM
structured_llm = llm.with_structured_output(
    OrderInfo,
    method="json_schema",
    strict=True
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract product name, quantity and unit price in euros "
        "from the customer order. "
        "Do not invent missing information. "
        "Use null for missing or unknown values."
    ),
    ("human", "{order}")
])

# Create LCEL chain
chain = prompt | structured_llm

# Receive user input
user_input = input("Enter your order: ")

# Execute chain
response = chain.invoke({
    "order": user_input
})

# Display structured JSON
print(json.dumps(response, indent=4))

# Display response type
print("Response type:", type(response))

# Access individual values
print("Product:", response["product"])
print("Quantity:", response["quantity"])
print("Unit price:", response["unit_price_eur"])