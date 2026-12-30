import json

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from function_tools import add, subtract, multiply, divide


# 1. Load environment variables
load_dotenv()


# 2. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 3. Define available tools
tools = [
    add,
    subtract,
    multiply,
    divide
]


# 4. Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools)


# 5. Start the application
if __name__ == "__main__":

    question = input("Enter your question: ")

    messages = [
        SystemMessage(
            content="""
            You are a mathematical assistant.
            Use the available calculator tools
            for arithmetic calculations.
            For general questions, respond normally.
            """
        ),
        HumanMessage(content=question)
    ]

    # 6. Invoke the LLM
    response = llm_with_tools.invoke(messages)

    # 7. Inspect the response
    print("\n--- AI CONTENT ---")
    print(response.content)

    print("\n--- TOOL CALLS ---")

    if response.tool_calls:

        print(json.dumps(response.tool_calls, indent=4))

        for tool_call in response.tool_calls:

            print("\nSelected tool:", tool_call["name"])
            print("Arguments:", tool_call["args"])
            print("Tool call ID:", tool_call["id"])

    else:

        print("No tool was selected.")