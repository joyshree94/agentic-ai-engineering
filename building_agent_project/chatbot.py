from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder
)

# Load environment variables
load_dotenv()

# 1. LLM integration
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define few-shot examples
examples = [
    {
        "input": "What is machine learning?",
        "output": (
            "Definition: Machine learning allows computers "
            "to learn patterns from data.\n"
            "Example: A system that detects spam emails."
        )
    },
    {
        "input": "What is a database?",
        "output": (
            "Definition: A database is an organized "
            "collection of information.\n"
            "Example: A database storing student records."
        )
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

# 3. Create reusable chat prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful {role}. "
        "Explain concepts in simple language. "
        "Provide a definition and an example when useful. "
        "Use previous conversations to answer questions."
    ),
    few_shot_prompt,
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# 4. Create LCEL chain
chain = prompt | llm

# 5. Initialize chat history
chat_history = []

# Customize chatbot role
role = input("Enter AI role: ")

print("Chatbot is ready. Type 'exit' to quit.")

# 6. Start conversation loop
while True:

    user_input = input("You: ")

    if user_input.strip().lower() == "exit":
        break

    # Execute chain
    response = chain.invoke({
        "role": role,
        "history": chat_history,
        "question": user_input
    })

    # Update chat history
    chat_history.append(
        HumanMessage(content=user_input)
    )

    chat_history.append(response)

    # Display AI response
    print("AI:", response.content)