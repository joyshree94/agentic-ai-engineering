import os
import time
import operator

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault(
    "LANGGRAPH_STRICT_MSGPACK",
    "true"
)

from typing import Annotated, Any
from typing_extensions import TypedDict, NotRequired

from openai import (
    APIError,
    APIConnectionError,
    RateLimitError,
    InternalServerError
)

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

from langgraph.prebuilt import ToolNode

from langgraph.checkpoint.sqlite import SqliteSaver

from function_tools import (
    add,
    subtract,
    multiply,
    divide
)


# 1. Define execution limits

MAX_ATTEMPTS = 3

MAX_TOOL_ROUNDS = 5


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

    temperature=0.3,

    max_retries=0,

    timeout=30

)

llm_with_tools = llm.bind_tools(tools)


# 4. Define system instructions

SYSTEM_INSTRUCTION = (

    "You are a helpful Agentic AI learning assistant. "

    "Provide clear educational explanations. "

    "Remember previous conversation details. "

    "Use calculator tools for arithmetic. "

    "Follow user preferences when appropriate."

)


# 5. Define tool execution schema

class ToolExecution(TypedDict):

    tool_name: str

    arguments: dict[str, Any]

    result: str

    tool_call_id: str

    status: str


# 6. Define custom agent state

class AgentState(MessagesState):

    user_instructions: NotRequired[str]

    status: NotRequired[str]

    turn_count: NotRequired[int]

    attempts: NotRequired[int]

    model_calls: NotRequired[int]

    tool_rounds: NotRequired[int]

    tool_count: NotRequired[int]

    last_error: NotRequired[str]

    tool_history: Annotated[
        list[ToolExecution],
        operator.add
    ]

    error_history: Annotated[
        list[str],
        operator.add
    ]

    execution_history: Annotated[
        list[str],
        operator.add
    ]


# 7. Prepare a new conversation turn

def prepare_turn(state: AgentState):

    print("--- PREPARING AGENT STATE ---")

    return {

        "status": "received",

        "attempts": 0,

        "model_calls": 0,

        "tool_rounds": 0,

        "last_error": "",

        "execution_history": [
            "New request received"
        ]

    }


# 8. Define assistant node

def assistant_node(state: AgentState):

    print("--- ASSISTANT NODE ---")

    attempt = state.get("attempts", 0) + 1

    model_calls = state.get("model_calls", 0) + 1


    try:

        response = llm_with_tools.invoke([

            SystemMessage(
                content=SYSTEM_INSTRUCTION
            ),

            *state["messages"]

        ])


    except APIError as error:

        error_name = type(error).__name__

        retryable = isinstance(

            error,

            (
                APIConnectionError,
                RateLimitError,
                InternalServerError
            )

        )

        # Insufficient quota should not
        # cause repeated retry attempts
        if getattr(error, "code", None) == "insufficient_quota":

            retryable = False


        if retryable and attempt < MAX_ATTEMPTS:

            status = "retry_requested"

        else:

            status = "failed"


        return {

            "status": status,

            "attempts": attempt,

            "model_calls": model_calls,

            "last_error": error_name,

            "error_history": [
                f"API attempt {attempt}: {error_name}"
            ],

            "execution_history": [
                f"API request failed: {error_name}"
            ]

        }


    # Check whether tools are requested

    if response.tool_calls:


        # Prevent excessive tool execution loops

        if state.get("tool_rounds", 0) >= MAX_TOOL_ROUNDS:

            return {

                "status": "failed",

                "model_calls": model_calls,

                "last_error": "Maximum tool rounds reached.",

                "error_history": [
                    "Maximum tool rounds reached"
                ],

                "execution_history": [
                    "Tool execution limit reached"
                ]

            }


        return {

            "messages": [response],

            "status": "tool_requested",

            "attempts": 0,

            "model_calls": model_calls,

            "last_error": "",

            "execution_history": [

                f"Assistant requested "

                f"{len(response.tool_calls)} tool call(s)"

            ]

        }


    # Final normal response

    return {

        "messages": [response],

        "status": "completed",

        "attempts": 0,

        "model_calls": model_calls,

        "last_error": "",

        "turn_count": state.get("turn_count", 0) + 1,

        "execution_history": [
            "Final response generated"
        ]

    }


# 9. Define routing function

def route_assistant(state: AgentState):

    status = state.get("status")

    if status == "tool_requested":

        return "tools"

    if status == "retry_requested":

        return "retry"

    if status == "failed":

        return "failure"

    return "finish"


# 10. Define tool execution node

tool_node = ToolNode(

    tools,

    handle_tool_errors=True

)


# 11. Record tool execution results

def record_tools(state: AgentState):

    print("--- RECORDING TOOLS ---")

    tool_messages = []

    requested_calls = {}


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

    errors = []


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


        if message.status == "error":

            errors.append(

                f"Tool error: {record['tool_name']}"

            )


        print(

            record["tool_name"],

            "->",

            record["result"]

        )


    return {

        "status": "tools_recorded",

        "tool_rounds": state.get("tool_rounds", 0) + 1,

        "tool_count": (

            state.get("tool_count", 0) + len(records)

        ),

        "tool_history": records,

        "error_history": errors,

        "execution_history": [

            f"Recorded {len(records)} tool result(s)"

        ]

    }


# 12. Define retry node

def retry_node(state: AgentState):

    attempt = state.get("attempts", 1)

    delay = min(

        2 ** (attempt - 1),

        8

    )


    print(

        f"Temporary API failure. "

        f"Retrying in {delay} second(s)."

    )


    time.sleep(delay)


    return {

        "status": "retrying",

        "execution_history": [

            f"Preparing API retry {attempt + 1}"

        ]

    }


# 13. Define failure node

def failure_node(state: AgentState):

    print("--- HANDLING FAILURE ---")

    error = state.get(

        "last_error",

        "Unknown execution error"

    )


    response = AIMessage(

        content=(

            "I could not complete your request. "

            f"Reason: {error}. "

            "Please try again later or check "

            "your application configuration."

        )

    )


    return {

        "messages": [response],

        "status": "failed",

        "execution_history": [

            "Workflow terminated after failure"

        ]

    }


# 14. Create workflow

workflow = StateGraph(AgentState)


# 15. Register nodes

workflow.add_node(

    "prepare_turn",

    prepare_turn

)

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

workflow.add_node(

    "retry",

    retry_node

)

workflow.add_node(

    "failure",

    failure_node

)


# 16. Connect nodes

workflow.add_edge(

    START,

    "prepare_turn"

)

workflow.add_edge(

    "prepare_turn",

    "assistant"

)

workflow.add_conditional_edges(

    "assistant",

    route_assistant,

    {

        "tools": "tools",

        "retry": "retry",

        "failure": "failure",

        "finish": END

    }

)

workflow.add_edge(

    "tools",

    "record_tools"

)

workflow.add_edge(

    "record_tools",

    "assistant"

)

workflow.add_edge(

    "retry",

    "assistant"

)

workflow.add_edge(

    "failure",

    END

)


# 17. Define thread configuration

def create_config(thread_id):

    return {

        "configurable": {

            "thread_id": thread_id

        },

        "recursion_limit": 100

    }


# 18. Display current state summary

def show_state(app, config):

    snapshot = app.get_state(config)

    state = snapshot.values

    print("\n--- AGENT STATE ---")

    print(

        "Status:",

        state.get("status", "No active state")

    )

    print(

        "Completed turns:",

        state.get("turn_count", 0)

    )

    print(

        "Model calls this turn:",

        state.get("model_calls", 0)

    )

    print(

        "Tool rounds this turn:",

        state.get("tool_rounds", 0)

    )

    print(

        "Total recorded tool calls:",

        state.get("tool_count", 0)

    )

    print(

        "Stored messages:",

        len(state.get("messages", []))

    )

    print(

        "Last error:",

        state.get("last_error", "")

    )

    print("Pending nodes:", snapshot.next)


# 19. Display stored conversation

def show_history(app, config):

    state = app.get_state(config).values

    print("\n--- CONVERSATION HISTORY ---")

    for message in state.get("messages", []):

        print(

            f"{message.type}: {message.content}"

        )


# 20. Display tool execution history

def show_tools(app, config):

    state = app.get_state(config).values

    print("\n--- TOOL HISTORY ---")

    for record in state.get("tool_history", []):

        for key, value in record.items():

            print(f"{key}: {value}")

        print("--------------------")


# 21. Display execution and error history

def show_logs(app, config):

    state = app.get_state(config).values

    print("\n--- EXECUTION HISTORY ---")

    for event in state.get("execution_history", []):

        print("-", event)


    print("\n--- ERROR HISTORY ---")

    for error in state.get("error_history", []):

        print("-", error)


# 22. Display final response

def display_result(result):

    print(

        "\nAI:",

        result["messages"][-1].content

    )

    print(

        "Status:",

        result.get("status")

    )


# 23. Execute application

if __name__ == "__main__":

    thread_id = input(

        "Enter conversation thread ID: "

    ).strip() or "default"


    with SqliteSaver.from_conn_string(

        "stateful_agent.sqlite"

    ) as checkpointer:


        # Compile graph with persistent memory

        app = workflow.compile(

            checkpointer=checkpointer

        )


        config = create_config(thread_id)


        print("\nStateful agent is ready.")

        print("Thread:", thread_id)

        print("Commands:")

        print("history     - View conversation")

        print("state       - View agent state")

        print("tools       - View tool history")

        print("logs        - View execution and errors")

        print("resume      - Resume unfinished execution")

        print("switch ID   - Switch conversation")

        print("exit        - Quit application")


        while True:

            user_input = input("\nYou: ").strip()


            if user_input.lower() == "exit":

                print("Goodbye!")

                break


            if user_input.lower() == "history":

                show_history(app, config)

                continue


            if user_input.lower() == "state":

                show_state(app, config)

                continue


            if user_input.lower() == "tools":

                show_tools(app, config)

                continue


            if user_input.lower() == "logs":

                show_logs(app, config)

                continue


            if user_input.lower().startswith("switch "):

                new_thread = user_input[7:].strip()

                if new_thread:

                    thread_id = new_thread

                    config = create_config(thread_id)

                    print(

                        "Switched to:",

                        thread_id

                    )

                continue


            if user_input.lower() == "resume":

                snapshot = app.get_state(config)

                if not snapshot.next:

                    print("No unfinished workflow.")

                    continue


                try:

                    result = app.invoke(

                        None,

                        config=config

                    )

                    display_result(result)


                except Exception as error:

                    print(

                        "Resume failed:",

                        type(error).__name__

                    )

                continue


            if not user_input:

                print("Please enter a message.")

                continue


            # Prevent starting a new request
            # while an earlier workflow is pending

            if app.get_state(config).next:

                print(

                    "An unfinished workflow exists. "

                    "Type 'resume' or switch threads."

                )

                continue


            instructions = input(

                "Additional instructions (optional): "

            ).strip()


            if instructions:

                message_content = (

                    f"Task instructions: {instructions}\n"

                    f"Question: {user_input}"

                )

            else:

                message_content = user_input


            try:

                result = app.invoke(

                    {

                        "messages": [

                            HumanMessage(

                                content=message_content

                            )

                        ],

                        "user_instructions": instructions

                    },

                    config=config

                )

                display_result(result)


            except Exception as error:

                print(

                    "Unexpected workflow error:",

                    type(error).__name__

                )

                print(

                    "Check the saved state before "

                    "attempting another request."

                )