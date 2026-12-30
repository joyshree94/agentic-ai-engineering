from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.errors import GraphRecursionError
from pydantic import ValidationError


# 1. Import previously developed tools
from function_tools import add, subtract, multiply, divide

from tool_schema import calculate_discount

from structured_tools import (
    delivery_tool,
    temperature_tool
)

from function_api_tools import weather_tool


# 2. Load environment variables
load_dotenv()


# 3. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 4. Register available tools
tools = [
    add,
    subtract,
    multiply,
    divide,
    calculate_discount,
    delivery_tool,
    temperature_tool,
    weather_tool
]


# 5. Define system instructions
system_prompt = """
You are an intelligent multi-tool assistant.

You can perform the following tasks:

1. Mathematical calculations.
2. Product discount calculations.
3. Delivery cost estimations.
4. Temperature conversions.
5. Current weather retrieval.

Follow these rules:

- Use appropriate tools for calculations.
- Use the weather tool for current temperatures.
- Use the temperature conversion tool when converting units.
- Use multiple tools when necessary.
- Do not invent current weather information.
- Do not invent missing tool arguments.
- Ask for clarification if required information is missing.
- Report validation and tool execution errors clearly.
- Delivery costs are based on simulated rates.
- Provide clear and concise final answers.
"""


# 6. Create the agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)


# 7. Display agent execution history
def display_tool_activity(messages):

    print("\n--- TOOL EXECUTION HISTORY ---")

    for message in messages:

        if isinstance(message, AIMessage):

            for tool_call in message.tool_calls:

                print("\nSelected tool:", tool_call["name"])
                print("Arguments:", tool_call["args"])

        elif isinstance(message, ToolMessage):

            print("Tool result:", message.content)


# 8. Define the assistant function
def run_assistant(question):

    try:

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config={
                "recursion_limit": 20
            }
        )

        messages = result["messages"]

        display_tool_activity(messages)

        return messages[-1].content

    except GraphRecursionError:

        return "Agent execution limit reached."

    except ValidationError:

        return "Invalid tool input. Please check your request."


# 9. Start the application
if __name__ == "__main__":

    print("Intelligent Multi-Tool Assistant")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":

            print("Goodbye!")
            break

        if not question:

            print("Please enter a question.")
            continue

        answer = run_assistant(question)

        print("\n--- FINAL RESPONSE ---")
        print("AI:", answer)