from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# Create LCEL chain
chain = prompt | llm

# Initialize empty chat history
chat_history = []

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # Execute chain with history and current question
    response = chain.invoke({
        "history": chat_history,
        "question": user_input
    })

    # Store user message
    chat_history.append(
        HumanMessage(content=user_input)
    )

    # Store AI response
    chat_history.append(response)

    print("AI:", response.content)