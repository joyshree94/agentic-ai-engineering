from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)
from langgraph.checkpoint.sqlite import SqliteSaver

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

# Define SQLite database location
database_path = Path(__file__).with_name(
    "l14_agent_memory.sqlite"
)

# Initialize persistent memory
with SqliteSaver.from_conn_string(
    str(database_path)
) as memory:

    # Compile graph with persistent memory
    graph = builder.compile(
        checkpointer=memory
    )

    print("Persistent Memory Chatbot")

    # Select conversation thread
    session_id = input(
        "Enter session ID: "
    ).strip()

    if not session_id:
        session_id = "default"

    # Configure conversation thread
    config = {
        "configurable": {
            "thread_id": session_id
        }
    }

    print("Active session:", session_id)
    print("Type 'exit' to quit.")

    # Conversation loop
    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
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

        # Display total messages in memory
        print(
            "Messages in memory:",
            len(result["messages"])
        )

print("\nConversation saved. Application closed.")