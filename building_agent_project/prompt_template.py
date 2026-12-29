from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize the language model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Create a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {role}."),
    ("human", "Explain {topic} in simple {language}.")
])

# Initialize the output parser
parser = StrOutputParser()

# Create an LCEL chain
chain = prompt | llm | parser

# Receive dynamic user input
role = input("Enter AI role: ")
topic = input("Enter topic: ")
language = input("Enter language: ")

# Execute the chain
response = chain.invoke({
    "role": role,
    "topic": topic,
    "language": language
})

# Display the response
print(response)