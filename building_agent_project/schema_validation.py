from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, ConfigDict, ValidationError

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Define Pydantic schema
class PersonInfo(BaseModel):
    #Configuring validation
    model_config = ConfigDict(
        extra="forbid", #extra="forbid" rejects unexpected fields.
        strict=True     #strict=True enforces data types without ordinary type coercion.
    )
    #Defining the schema
    name: str | None
    country: str | None
    subject: str | None

# Initialize JSON parser
parser = JsonOutputParser()

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract name, country and subject from the text. "
        "Include all three fields. "
        "Use null for missing information. "
        "{format_instructions}"
    ),
    ("human", "{text}")
])

# Create LCEL chain
chain = prompt | llm | parser

# Receive user input
user_input = input("Enter your information: ")

# Generate structured data
response = chain.invoke({
    "text": user_input,
    "format_instructions": parser.get_format_instructions()
})

# Validate structured data
try:

    validated_data = PersonInfo.model_validate(response)

    print("Validation successful!")
    print(validated_data.model_dump_json(indent=4))

except ValidationError as error:

    print("Validation failed!")
    print(error)