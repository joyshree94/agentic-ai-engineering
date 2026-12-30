from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.messages.utils import trim_messages
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)

# Maximum messages sent to LLM
MAX_MESSAGES = 5

# Define chatbot node
def chatbot(state: MessagesState):

    # Retrieve complete conversation history
    all_messages = state["messages"]

    # Trim conversation history
    trimmed_messages = trim_messages(
        all_messages,
        max_tokens=MAX_MESSAGES,
        token_counter=len,
        strategy="last",
        start_on="human",
        allow_partial=False
    )

    # Display memory information
    print(
        "\nMessages before trimming:",
        len(all_messages)
    )

    print(
        "Messages sent to LLM:",
        len(trimmed_messages)
    )

    # Send trimmed context to LLM
    response = llm.invoke(trimmed_messages)

    # Return only new AI response
    return {"messages": [response]}


# Create workflow
builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# Initialize memory
memory = InMemorySaver()

# Compile workflow
graph = builder.compile(
    checkpointer=memory
)

# Define session configuration
config = {
    "configurable": {
        "thread_id": "trimming_session"
    }
}

# Start chatbot
print("Message Trimming Chatbot")
print("Maximum context messages:", MAX_MESSAGES)
print("Commands: /memory, exit")

while True:

    user_input = input("\nYou: ").strip()

    if user_input.lower() == "exit":
        break

    if not user_input:
        continue

    # Inspect complete conversation memory
    if user_input == "/memory":

        state = graph.get_state(config)

        messages = state.values.get("messages", [])

        print("\n--- Full Conversation Memory ---")

        for index, message in enumerate(
            messages, start=1
        ):

            print(
                f"{index}. {message.type}: "
                f"{message.content}"
            )

        print(
            "Total stored messages:",
            len(messages)
        )

        continue

    # Execute graph
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config
    )

    # Display AI response
    print("AI:", result["messages"][-1].content)

    # Display complete memory size
    print(
        "Total stored messages:",
        len(result["messages"])
    )