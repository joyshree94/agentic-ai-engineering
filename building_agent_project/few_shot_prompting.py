from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate
)
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Define few-shot examples
examples = [
    {
        "input": "I love this restaurant.",
        "output": "Positive"
    },
    {
        "input": "The service was terrible.",
        "output": "Negative"
    },
    {
        "input": "The restaurant opens at 10 AM.",
        "output": "Neutral"
    }
]

# Define the example format
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")
])

# Construct few-shot prompt
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples
)

# Construct final prompt
final_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Classify sentiment as Positive, Negative, or Neutral. "
     "Return only the classification."),
    few_shot_prompt,
    ("human", "{input}")
])

# Initialize output parser
parser = StrOutputParser()

# Create LCEL chain
chain = final_prompt | llm | parser

# Receive user input
user_input = input("Enter your review: ")

# Execute the chain
response = chain.invoke({
    "input": user_input
})

# Display classification
print("Sentiment:", response)