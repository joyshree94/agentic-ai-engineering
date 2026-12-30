import json
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch
)

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define structured output schemas
class SentimentResult(BaseModel):
    sentiment: Literal[
        "positive", "negative", "neutral", "mixed"
    ]


class IssueResult(BaseModel):
    issues: list[str]


class RecommendationResult(BaseModel):
    recommendations: list[str]


# 3. Define preprocessing function
def clean_feedback(text):

    return {
        "feedback": text,
        "cleaned_feedback": " ".join(text.split())
    }


preprocessing = RunnableLambda(clean_feedback)


# 4. Create reusable text chain function
def create_text_chain(instruction):

    prompt = ChatPromptTemplate.from_messages([
        ("system", instruction),
        ("human", "{cleaned_feedback}")
    ])

    return prompt | llm | StrOutputParser()


# 5. Create summarization chain
summary_chain = create_text_chain(
    "Summarize customer feedback in one clear sentence."
)

# 6. Create sentiment classification chain
sentiment_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Classify sentiment as positive, negative, neutral or mixed."
    ),
    ("human", "{cleaned_feedback}")
])

sentiment_chain = (
    sentiment_prompt
    | llm.with_structured_output(
        SentimentResult,
        method="json_schema",
        strict=True
    )
    | RunnableLambda(lambda result: result.sentiment)
)

# 7. Create issue extraction chain
issues_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract the actual problems mentioned by the customer. "
        "Return an empty list if no problems are mentioned."
    ),
    ("human", "{cleaned_feedback}")
])

issues_chain = (
    issues_prompt
    | llm.with_structured_output(
        IssueResult,
        method="json_schema",
        strict=True
    )
    | RunnableLambda(lambda result: result.issues)
)

# 8. Create parallel analysis
parallel_analysis = RunnableParallel(
    feedback=RunnableLambda(
        lambda data: data["feedback"]
    ),
    cleaned_feedback=RunnableLambda(
        lambda data: data["cleaned_feedback"]
    ),
    summary=summary_chain,
    sentiment=sentiment_chain,
    issues=issues_chain
)

# 9. Create recommendation chain
recommendation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Generate up to three practical business recommendations "
        "based on the feedback analysis. "
        "Do not invent customer problems."
    ),
    (
        "human",
        "Summary: {summary}\n"
        "Sentiment: {sentiment}\n"
        "Issues: {issues}"
    )
])

recommendation_chain = (
    recommendation_prompt
    | llm.with_structured_output(
        RecommendationResult,
        method="json_schema",
        strict=True
    )
    | RunnableLambda(
        lambda result: result.recommendations
    )
)

# 10. Create customer response chains
positive_chain = create_text_chain(
    "Write a friendly thank-you response to the customer."
)

negative_chain = create_text_chain(
    "Write an empathetic and professional response. "
    "Acknowledge concerns and suggest appropriate next steps. "
    "Do not promise actions that have not been taken."
)

neutral_chain = create_text_chain(
    "Write a helpful and professional customer response."
)

# 11. Create conditional routing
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

# 12. Create complete multi-step workflow
workflow = (
    preprocessing
    | parallel_analysis
    | RunnablePassthrough.assign(
        recommendations=recommendation_chain,
        customer_response=response_branch
    )
)

# 13. Select execution mode
print("1. Analyze single feedback")
print("2. Analyze multiple feedback entries")

choice = input("Select mode: ")

# 14. Single feedback mode
if choice == "1":

    feedback = input("Enter customer feedback: ")

    result = workflow.invoke(feedback)

    print(json.dumps(result, indent=4))

# 15. Batch feedback mode
elif choice == "2":

    feedback_list = [
        "The food was excellent.",
        "The service was extremely slow.",
        "Great food but unfriendly staff."
    ]

    results = workflow.batch(
        feedback_list,
        config={"max_concurrency": 2}
    )

    print(json.dumps(results, indent=4))

else:

    print("Invalid choice.")