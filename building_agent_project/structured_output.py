import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Initialize JSON output parser
parser = JsonOutputParser()

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract the name, country and subject from the text. "
        "Use null for missing information. "
        "{format_instructions}"
    ),
    ("human", "{text}")
])

# Create LCEL chain
chain = prompt | llm | parser

# Receive user input
user_input = input("Enter your information: ")

# Execute the chain
response = chain.invoke({
    "text": user_input,
    "format_instructions": parser.get_format_instructions()
})

# Display formatted JSON
print(json.dumps(response, indent=4))

# Access individual fields
print("Name:", response["name"])
print("Country:", response["country"])
print("Subject:", response["subject"])