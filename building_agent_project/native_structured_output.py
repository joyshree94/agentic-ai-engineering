from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Define Pydantic schema
class PersonInfo(BaseModel):
    name: str | None
    country: str | None
    subject: str | None

# Create structured LLM
structured_llm = llm.with_structured_output(  #with_structured_output()
    PersonInfo,
    method="json_schema",      #Uses the provider's native JSON Schema-based structured output capability.
    strict=True  #Requests strict schema adherence from the provider. 
                #The supplied schema must satisfy the provider's supported schema restrictions
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract the person's name, country and subject "
        "from the text. Do not invent missing information. "
        "Use null for missing information."
    ),
    ("human", "{text}")
])

# Create LCEL chain
chain = prompt | structured_llm

# Receive user input
user_input = input("Enter your information: ")

# Execute chain
response = chain.invoke({
    "text": user_input
})

# Display structured output
print(response.model_dump_json(indent=4))

# Access individual fields
print("Name:", response.name)
print("Country:", response.country)
print("Subject:", response.subject)