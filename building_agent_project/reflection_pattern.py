from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

parser = StrOutputParser()

# 2. Create generator prompt
generator_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Write a professional response to customer feedback."
    ),
    ("human", "{feedback}")
])

# 3. Create reflection prompt
reflection_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a customer service quality reviewer. "
        "Evaluate the response for professionalism, "
        "empathy, completeness and accuracy. "
        "Identify weaknesses and suggest improvements."
    ),
    (
        "human",
        "Customer feedback: {feedback}\n"
        "Generated response: {draft}"
    )
])

# 4. Create refinement prompt
refinement_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Improve the customer response using the review. "
        "Address the identified weaknesses. "
        "Do not invent facts or promise actions "
        "that have not been taken."
    ),
    (
        "human",
        "Customer feedback: {feedback}\n"
        "Original response: {draft}\n"
        "Review: {reflection}"
    )
])

# 5. Create LCEL chains
generator_chain = generator_prompt | llm | parser

reflection_chain = reflection_prompt | llm | parser

refinement_chain = refinement_prompt | llm | parser

# 6. Receive customer feedback
feedback = input("Enter customer feedback: ")

# 7. Generate initial response
draft = generator_chain.invoke({
    "feedback": feedback
})

# 8. Reflect on the response
reflection = reflection_chain.invoke({
    "feedback": feedback,
    "draft": draft
})

# 9. Generate improved response
final_response = refinement_chain.invoke({
    "feedback": feedback,
    "draft": draft,
    "reflection": reflection
})

# 10. Display results
print("\n--- INITIAL RESPONSE ---")
print(draft)

print("\n--- REFLECTION ---")
print(reflection)

print("\n--- IMPROVED RESPONSE ---")
print(final_response)