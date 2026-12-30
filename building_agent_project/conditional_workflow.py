import json
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough
)

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define sentiment schema
class SentimentResult(BaseModel):

    sentiment: Literal[
        "positive",
        "negative",
        "neutral",
        "mixed"
    ]


# 3. Create structured LLM
structured_llm = llm.with_structured_output(
    SentimentResult,
    method="json_schema",
    strict=True
)

# 4. Create classification prompt
classification_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Classify the customer feedback as positive, "
        "negative, neutral or mixed."
    ),
    ("human", "{feedback}")
])

# 5. Create classification chain
classification_chain = (
    classification_prompt
    | structured_llm
    | RunnableLambda(lambda result: result.sentiment)
)

# 6. Create positive response prompt
positive_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Write a friendly thank-you response to the customer."
    ),
    ("human", "{feedback}")
])

# 7. Create negative or mixed response prompt
negative_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Write a professional and empathetic response. "
        "Acknowledge the customer's concerns and suggest "
        "appropriate next steps. Do not promise actions "
        "that have not been taken."
    ),
    ("human", "{feedback}")
])

# 8. Create neutral response prompt
neutral_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Write a helpful and professional response "
        "to the customer's feedback."
    ),
    ("human", "{feedback}")
])

# 9. Create response chains
positive_chain = positive_prompt | llm | StrOutputParser()

negative_chain = negative_prompt | llm | StrOutputParser()

neutral_chain = neutral_prompt | llm | StrOutputParser()

# 10. Create conditional branches
response_branch = RunnableBranch(
    (
        lambda data: data["sentiment"] == "positive",
        positive_chain
    ),
    (
        lambda data: data["sentiment"] in ["negative", "mixed"],
        negative_chain
    ),
    neutral_chain
)

# 11. Create complete workflow
workflow = (
    RunnablePassthrough.assign(
        sentiment=classification_chain
    )
    |
    RunnablePassthrough.assign(
        response=response_branch
    )
)

# 12. Receive customer feedback
user_input = input("Enter customer feedback: ")

# 13. Execute workflow
result = workflow.invoke({
    "feedback": user_input
})

# 14. Display result
print(json.dumps(result, indent=4))