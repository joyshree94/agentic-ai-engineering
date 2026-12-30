from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import ToolNode, tools_condition

from langgraph.errors import GraphRecursionError


# 1. Import tools from Lesson 9
from function_tools import add, subtract, multiply, divide


# 2. Load environment variables
load_dotenv()


# 3. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 4. Define available tools
tools = [
    add,
    subtract,
    multiply,
    divide
]


# 5. Bind tools to the model
llm_with_tools = llm.bind_tools(tools)


# 6. Define system instructions
system_message = SystemMessage(
    content="""
    You are a mathematical assistant.

    Use the available calculator tools for arithmetic.

    Use tool results to generate accurate answers.

    If a calculation requires multiple steps,
    execute the necessary tools.

    Explain errors clearly.

    Respond normally to general questions.
    """
)


# 7. Define assistant node
def assistant_node(state: MessagesState):

    print("\n--- ASSISTANT NODE ---")

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }


# 8. Create tool execution node
tool_node = ToolNode(
    tools,
    handle_tool_errors=True
)


# 9. Create graph
workflow = StateGraph(MessagesState)


# 10. Register nodes
workflow.add_node(
    "assistant",
    assistant_node
)

workflow.add_node(
    "tools",
    tool_node
)


# 11. Define entry point
workflow.add_edge(
    START,
    "assistant"
)


# 12. Define conditional routing
workflow.add_conditional_edges(
    "assistant",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)


# 13. Create tool execution loop
workflow.add_edge(
    "tools",
    "assistant"
)


# 14. Compile graph
app = workflow.compile()


# 15. Display tool execution history
def display_history(messages):

    print("\n--- TOOL EXECUTION HISTORY ---")

    for message in messages:

        if isinstance(message, AIMessage):

            for tool_call in message.tool_calls:

                print("Selected tool:", tool_call["name"])
                print("Arguments:", tool_call["args"])

        elif isinstance(message, ToolMessage):

            print("Tool result:", message.content)


# 16. Execute application
if __name__ == "__main__":

    question = input("Enter your question: ").strip()

    if not question:

        print("Error: Please enter a question.")

    else:

        try:

            result = app.invoke(
                {
                    "messages": [
                        HumanMessage(content=question)
                    ]
                },
                config={
                    "recursion_limit": 20
                }
            )

            display_history(result["messages"])

            print("\n--- FINAL RESPONSE ---")
            print(result["messages"][-1].content)

        except GraphRecursionError:

            print("Error: Agent execution limit reached.")