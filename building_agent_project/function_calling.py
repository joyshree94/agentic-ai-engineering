from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# Define available functions
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


# Register available functions
functions = {
    "multiply": multiply,
    "add": add
}

# Bind functions to the LLM
llm_with_tools = llm.bind_tools(
    [multiply, add],
    strict=True
)

# Receive user input
user_input = input("Enter your question: ")

# Initialize messages
messages = [
    HumanMessage(content=user_input)
]

# Ask the LLM to determine whether a function is needed
response = llm_with_tools.invoke(messages)

# Check for function calls
if response.tool_calls:

    messages.append(response)

    for tool_call in response.tool_calls:

        # Extract function name and arguments
        function_name = tool_call["name"]
        arguments = tool_call["args"]

        print("Function:", function_name)
        print("Arguments:", arguments)

        # Execute selected function
        result = functions[function_name](**arguments)

        print("Function result:", result)

        # Send result back to the LLM
        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

    # Generate final answer
    final_response = llm.invoke(messages)

    print("AI:", final_response.content)

else:

    print("AI:", response.content)