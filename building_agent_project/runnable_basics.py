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

# 2. Define Python text-processing function
def clean_text(text):

    cleaned_text = " ".join(text.split())

    return {
        "text": cleaned_text
    }


# 3. Convert function into Runnable
text_cleaner = RunnableLambda(clean_text)

# 4. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Summarize the customer feedback in one clear sentence."
    ),
    ("human", "{text}")
])

# 5. Initialize output parser
parser = StrOutputParser()

# 6. Create multi-component LCEL chain
chain = text_cleaner | prompt | llm | parser

# 7. Receive user input
user_input = input("Enter customer feedback: ")

# 8. Execute workflow
response = chain.invoke(user_input)

# 9. Display result
print("Summary:", response)