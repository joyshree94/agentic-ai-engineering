from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)

# Define chatbot node
def chatbot(state: MessagesState):

    response = llm.invoke(state["messages"])

    return {"messages": [response]}


# Create workflow
builder = StateGraph(MessagesState)

# Add node
builder.add_node("chatbot", chatbot)

# Add edges
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# Compile graph
graph = builder.compile()

# Initialize short-term memory
chat_history = []

print("Short-Term Memory Chatbot")
print("Type 'exit' to quit.")

# Conversation loop
while True:

    user_input = input("\nYou: ")

    if user_input.lower().strip() == "exit":
        break

    if not user_input.strip():
        continue

    # Add new user message
    chat_history.append(
        HumanMessage(content=user_input)
    )

    # Execute workflow
    result = graph.invoke({
        "messages": chat_history
    })

    # Retain updated conversation history
    chat_history = result["messages"]

    # Display AI response
    print("AI:", chat_history[-1].content)

    # Display memory size
    print("Messages in memory:", len(chat_history))