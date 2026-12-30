from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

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

# 4. Create recommendation prompt
recommendation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Based on the customer feedback summary, "
        "provide three practical business improvement recommendations."
    ),
    ("human", "{summary}")
])

# 5. Create individual chains
summary_chain = summary_prompt | llm | parser

recommendation_chain = recommendation_prompt | llm | parser

# 6. Convert summary into required input format
format_summary = RunnableLambda(
    lambda summary: {"summary": summary}
)

# 7. Create complete sequential workflow
workflow = (
    summary_chain
    | format_summary
    | recommendation_chain
)

# 8. Receive customer feedback
user_input = input("Enter customer feedback: ")

# 9. Execute complete workflow
response = workflow.invoke({
    "feedback": user_input
})

# 10. Display final result
print("\nBusiness recommendations:")
print(response)