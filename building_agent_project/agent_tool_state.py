import operator

from dotenv import load_dotenv

from typing import Annotated, Any
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from function_tools import (
    add,
    subtract,
    multiply,
    divide
)


# 1. Load environment variables
load_dotenv()


# 2. Define available tools
tools = [
    add,
    subtract,
    multiply,
    divide
]


# 3. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 4. Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools)


# 5. Define tool execution record
class ToolExecution(TypedDict):

    tool_name: str

    arguments: dict[str, Any]

    result: str

    tool_call_id: str

    status: str


# 6. Define custom agent state
class AgentState(MessagesState):

    status: str

    tool_count: int

    tool_history: Annotated[
        list[ToolExecution],
        operator.add
    ]

    execution_history: Annotated[
        list[str],
        operator.add
    ]


# 7. Define assistant node
def assistant_node(state: AgentState):

    print("--- ASSISTANT NODE ---")

    response = llm_with_tools.invoke(
        state["messages"]
    )

    if response.tool_calls:

        return {
            "messages": [response],

            "status": "tool_requested",

            "execution_history": [
                f"Assistant requested "
                f"{len(response.tool_calls)} tool call(s)"
            ]
        }

    return {
        "messages": [response],

        "status": "completed",

        "execution_history": [
            "Final response generated"
        ]
    }


# 8. Define tool recording node
def record_tools(state: AgentState):

    print("--- RECORDING TOOL EXECUTION ---")

    tool_messages = []

    requested_calls = {}


    # Find the latest batch of tool results
    # and its corresponding AIMessage
    for message in reversed(state["messages"]):

        if isinstance(message, ToolMessage):

            tool_messages.append(message)

        elif isinstance(message, AIMessage):

            requested_calls = {
                call["id"]: call

                for call in message.tool_calls

                if call.get("id")
            }

            break

        else:

            break


    records = []


    # Record tool results in their message order
    for message in reversed(tool_messages):

        request = requested_calls.get(
            message.tool_call_id,
            {}
        )

        record = {
            "tool_name": request.get(
                "name",
                message.name or "unknown"
            ),

            "arguments": request.get("args", {}),

            "result": str(message.content),

            "tool_call_id": message.tool_call_id,

            "status": message.status
        }

        records.append(record)

        print(
            "Tool:",
            record["tool_name"]
        )

        print(
            "Result:",
            record["result"]
        )


    return {

        "status": "tools_recorded",

        "tool_count": (
            state["tool_count"] + len(records)
        ),

        "tool_history": records,

        "execution_history": [
            f"Recorded {len(records)} tool result(s)"
        ]

    }


# 9. Create tool execution node
tool_node = ToolNode(
    tools,
    handle_tool_errors=True
)


# 10. Create workflow
workflow = StateGraph(AgentState)


# 11. Register nodes
workflow.add_node(
    "assistant",
    assistant_node
)

workflow.add_node(
    "tools",
    tool_node
)

workflow.add_node(
    "record_tools",
    record_tools
)


# 12. Connect nodes
workflow.add_edge(
    START,
    "assistant"
)

workflow.add_conditional_edges(
    "assistant",
    tools_condition
)

workflow.add_edge(
    "tools",
    "record_tools"
)

workflow.add_edge(
    "record_tools",
    "assistant"
)


# 13. Compile workflow
app = workflow.compile()


# 14. Execute application
if __name__ == "__main__":

    user_input = input("Enter your request: ").strip()

    if not user_input:

        print("Request cannot be empty.")

    else:

        initial_state = {

            "messages": [

                SystemMessage(
                    content=(
                        "You are a helpful assistant. "
                        "Use calculator tools for arithmetic. "
                        "Explain the final result clearly."
                    )
                ),

                HumanMessage(content=user_input)

            ],

            "status": "received",

            "tool_count": 0,

            "tool_history": [],

            "execution_history": [
                "Request received"
            ]

        }


        result = app.invoke(

            initial_state,

            config={
                "recursion_limit": 30
            }

        )


        print("\n--- FINAL RESPONSE ---")

        print(
            result["messages"][-1].content
        )


        print("\n--- AGENT STATUS ---")

        print(result["status"])


        print("\n--- TOTAL TOOL COUNT ---")

        print(result["tool_count"])


        print("\n--- TOOL EXECUTION HISTORY ---")

        for record in result["tool_history"]:

            for key, value in record.items():

                print(f"{key}: {value}")

            print("--------------------")


        print("\n--- WORKFLOW EXECUTION HISTORY ---")

        for event in result["execution_history"]:

            print("-", event)