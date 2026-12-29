from dotenv import load_dotenv
from langchain_openai import ChatOpenAI #langchain

# Load environment variables
load_dotenv() #Loads your API key from the .env file.

# Initialize the language model
llm = ChatOpenAI(                   #Initializes the chat model interface.
    model="gpt-4.1-mini",           #Specifies which language model to use.
    temperature=0.3                 #Generally encourages more consistent responses.    
)

# Send a message to the model
response = llm.invoke("What is LangChain?")

# Display the response
print(response.content)         #response.content	Extracts the response content.