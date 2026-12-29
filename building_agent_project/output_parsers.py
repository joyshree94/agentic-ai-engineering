from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ConfigDict

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Define Pydantic schema
class PersonInfo(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    name: str | None = Field(
        description="Name of the person"
    )

    country: str | None = Field(
        description="Country where the person lives"
    )

    subject: str | None = Field(
        description="Subject the person is studying"
    )

# Initialize output parser with schema
parser = PydanticOutputParser(
    pydantic_object=PersonInfo
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract information from the text. "
        "Use null for missing information. "
        "{format_instructions}"
    ),
    ("human", "{text}")
])

# Create LCEL chain
chain = prompt | llm | parser

# Receive user input
user_input = input("Enter your information: ")

# Execute chain
try:

    response = chain.invoke({
        "text": user_input,
        "format_instructions": parser.get_format_instructions()
    })

    print("Validated JSON:")
    print(response.model_dump_json(indent=4))

    print("Name:", response.name)
    print("Country:", response.country)
    print("Subject:", response.subject)

except OutputParserException as error:

    print("Parsing or validation failed!")
    print(error)