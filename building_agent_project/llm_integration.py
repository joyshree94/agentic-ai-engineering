from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

# Initialize the language model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Send a message to the model
response = llm.invoke("What is LangChain?")

# Display the response
print(response.content)