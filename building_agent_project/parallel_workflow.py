import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda
)

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Initialize output parser
parser = StrOutputParser()

# 3. Create summarization prompt
summary_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Summarize the customer feedback in one clear sentence."
    ),
    ("human", "{feedback}")
])

# 4. Create sentiment analysis prompt
sentiment_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Classify the sentiment as Positive, Negative, "
        "Neutral or Mixed. Return only the classification."
    ),
    ("human", "{feedback}")
])

# 5. Create issue extraction prompt
issues_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract the main problems from the customer feedback. "
        "Do not invent additional problems."
    ),
    ("human", "{feedback}")
])

# 6. Create individual chains
summary_chain = summary_prompt | llm | parser

sentiment_chain = sentiment_prompt | llm | parser

issues_chain = issues_prompt | llm | parser

# 7. Create parallel workflow
workflow = RunnableParallel(
    feedback=RunnableLambda(
        lambda data: data["feedback"]
    ),
    summary=summary_chain,
    sentiment=sentiment_chain,
    issues=issues_chain
)

# 8. Receive customer feedback
user_input = input("Enter customer feedback: ")

# 9. Execute all operations
response = workflow.invoke({
    "feedback": user_input
})

# 10. Display combined result
print(json.dumps(response, indent=4))