from dotenv import load_dotenv
from pydantic import ValidationError

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from function_tools import add, subtract, multiply, divide


# 1. Load environment variables
load_dotenv()


# 2. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 3. Define available tools
tools = [add, subtract, multiply, divide]


# 4. Create a tool registry
tool_registry = {
    tool.name: tool
    for tool in tools
}


# 5. Bind tools to the model
llm_with_tools = llm.bind_tools(tools)


# 6. Define maximum model calls
MAX_MODEL_CALLS = 5


# 7. Implement manual tool calling
def run_assistant(question):

    messages = [
        SystemMessage(
            content="""
            You are a mathematical assistant.
            Use the available tools for calculations.
            Use tool results to generate your final answer.
            Explain any calculation errors clearly.
            """
        ),
        HumanMessage(content=question)
    ]

    for iteration in range(MAX_MODEL_CALLS):

        print(f"\n--- MODEL CALL {iteration + 1} ---")

        # Call the LLM
        response = llm_with_tools.invoke(messages)

        # Save the AI response
        messages.append(response)

        # Stop if tool call arguments could not be parsed
        if response.invalid_tool_calls:
            return "The model generated an invalid tool call."

        # Return the final answer when no tools are needed
        if not response.tool_calls:
            return response.content

        # Stop before exceeding the model-call limit
        if iteration == MAX_MODEL_CALLS - 1:
            return "Maximum model-call limit reached."

        # Execute each requested tool
        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print("Selected tool:", tool_name)
            print("Arguments:", tool_args)

            selected_tool = tool_registry.get(tool_name)

            # Handle unavailable tools
            if selected_tool is None:

                result = "Error: Tool not available."

            else:

                try:
                    result = selected_tool.invoke(tool_args)

                except ValidationError:
                    result = "Error: Invalid tool arguments."

            print("Tool result:", result)

            # Return the result to the model
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id,
                    name=tool_name
                )
            )

    return "Unable to complete the request."


# 8. Start the application
if __name__ == "__main__":

    question = input("Enter your question: ")

    final_answer = run_assistant(question)

    print("\n--- FINAL RESPONSE ---")
    print(final_answer)