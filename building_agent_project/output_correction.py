from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ConfigDict

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define schema
class Product(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    product: str
    quantity: int | None = Field(ge=1)
    price: float | None = Field(ge=0)


# 3. Initialize output parser
parser = PydanticOutputParser(
    pydantic_object=Product
)

# 4. Create correction prompt
correction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Correct the invalid structured output. "
        "Follow the expected schema. "
        "Use the original user input as the source of truth. "
        "Do not invent missing information. "
        "Use null for missing quantity or price. "
        "{format_instructions}"
    ),
    (
        "human",
        "Original input:\n{original_input}\n\n"
        "Invalid output:\n{invalid_output}\n\n"
        "Validation error:\n{error}"
    )
])

# 5. Create correction chain
correction_chain = (
    correction_prompt | llm | StrOutputParser()
)

# 6. Define automatic correction function
def parse_with_correction(
    original_input,
    raw_output,
    max_retries=2
):

    for attempt in range(max_retries + 1):

        try:

            response = parser.parse(raw_output)

            print("\nValidation successful!")

            return response

        except OutputParserException as error:

            print(f"\nAttempt {attempt + 1} failed.")
            print(error)

            # Stop after reaching retry limit
            if attempt == max_retries:

                print("Maximum retries reached.")
                return None

            print("Attempting automatic correction...")

            # Ask LLM to correct invalid response
            raw_output = correction_chain.invoke({
                "original_input": original_input,
                "invalid_output": raw_output,
                "error": str(error),
                "format_instructions":
                    parser.get_format_instructions()
            })

            print("Corrected output:", raw_output)


# 7. Original customer input
original_input = "I want 2 notebooks for 4.50 euros each."

# 8. Simulated invalid LLM output
invalid_response = '''
{
    "product": "Notebook",
    "quantity": "two",
    "price": 4.5
}
'''

# 9. Execute automatic correction
result = parse_with_correction(
    original_input,
    invalid_response
)

# 10. Display validated result
if result is not None:

    print("\nFinal validated output:")
    print(result.model_dump_json(indent=4))