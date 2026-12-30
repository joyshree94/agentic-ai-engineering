from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)


# 1. Load environment variables
load_dotenv()


# 2. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)


# 3. Define system instructions
SYSTEM_INSTRUCTION = (
    "You are a helpful Agentic AI teacher. "
    "Remember previous conversation details "
    "and provide clear educational explanations."
)


# 4. Extend MessagesState
class AgentState(MessagesState):

    turn_count: int


# 5. Define assistant node
def assistant_node(state: AgentState):

    response = llm.invoke(
        state["messages"]
    )

    return {
        "messages": [response],

        "turn_count": state["turn_count"] + 1
    }


# 6. Create workflow
workflow = StateGraph(AgentState)


# 7. Register assistant node
workflow.add_node(
    "assistant",
    assistant_node
)


# 8. Connect nodes
workflow.add_edge(
    START,
    "assistant"
)

workflow.add_edge(
    "assistant",
    END
)


# 9. Compile workflow
app = workflow.compile()


# 10. Create initial conversation state
def create_initial_state():

    return {
        "messages": [
            SystemMessage(
                content=SYSTEM_INSTRUCTION
            )
        ],

        "turn_count": 0
    }


# 11. Display conversation history
def display_history(state: AgentState):

    print("\n--- CONVERSATION HISTORY ---")

    for message in state["messages"]:

        if isinstance(message, SystemMessage):

            role = "System"

        elif isinstance(message, HumanMessage):

            role = "User"

        elif isinstance(message, AIMessage):

            role = "AI"

        else:

            role = message.type

        print(f"{role}: {message.content}")

    print(
        "\nCompleted turns:",
        state["turn_count"]
    )

    print(
        "Total messages:",
        len(state["messages"])
    )


# 12. Execute conversational application
if __name__ == "__main__":

    state = create_initial_state()

    print("Stateful chatbot is ready.")

    print("Type 'history' to view messages.")
    print("Type 'clear' to reset conversation.")
    print("Type 'exit' to quit.")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":

            print("Goodbye!")
            break


        if user_input.lower() == "history":

            display_history(state)
            continue


        if user_input.lower() == "clear":

            state = create_initial_state()

            print("Conversation history cleared.")
            continue


        if not user_input:

            print("Please enter a message.")
            continue


        # Pass previous history and new message
        state = app.invoke({

            "messages": state["messages"] + [
                HumanMessage(content=user_input)
            ],

            "turn_count": state["turn_count"]

        })


        # Display the latest AI message
        response = state["messages"][-1]

        print("AI:", response.content)

        print(
            "Completed turns:",
            state["turn_count"]
        )