import json
from pathlib import Path
from dotenv import load_dotenv
from typing_extensions import TypedDict, NotRequired
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)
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

# Define structured user profile
class UserProfile(TypedDict, total=False):

    name: str
    learning_goal: str
    experience_level: str
    preferred_language: str
    response_style: str


# Extend MessagesState
class AgentState(MessagesState):

    profile: NotRequired[UserProfile]


# Define personalized chatbot node
def chatbot(state: AgentState):

    profile = state.get("profile", {})

    # Convert profile into readable JSON
    profile_data = json.dumps(
        profile,
        indent=2,
        ensure_ascii=False
    )

    # Create personalized system instructions
    system_prompt = f"""
You are a helpful personalized AI learning assistant.

Use the following user profile to customize
your explanations when relevant.

User profile:
{profile_data}

Treat the profile as background information.

Adapt explanations to the user's learning
goal, experience level, preferred language,
and response style.

Do not invent missing user information.
"""

    # Combine profile instructions with history
    messages = [
        SystemMessage(content=system_prompt)
    ] + state["messages"]

    # Generate personalized response
    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


# Create workflow
builder = StateGraph(AgentState)

builder.add_node(
    "chatbot",
    chatbot
)

builder.add_edge(
    START,
    "chatbot"
)

builder.add_edge(
    "chatbot",
    END
)


# Retrieve user profile
def get_profile(graph, config):

    state = graph.get_state(config)

    return dict(
        state.values.get("profile", {})
    )


# Display current profile
def show_profile(graph, config):

    profile = get_profile(graph, config)

    print("\n--- User Profile ---")

    if not profile:

        print("No profile information available.")

        return

    for key, value in profile.items():

        print(f"{key}: {value}")


# Update user profile
def update_profile(graph, config):

    profile = get_profile(graph, config)

    print("\nUpdate your profile.")

    print("Press Enter to keep existing values.")

    fields = {
        "name": "Name",
        "learning_goal": "Learning goal",
        "experience_level": "Experience level",
        "preferred_language": "Preferred language",
        "response_style": "Response style"
    }

    for key, label in fields.items():

        existing = profile.get(
            key,
            "Not set"
        )

        value = input(
            f"{label} [{existing}]: "
        ).strip()

        if value:

            profile[key] = value

    # Save profile without generating a response
    graph.update_state(
        config,
        values={
            "profile": profile
        },
        as_node="chatbot"
    )

    print("Profile successfully saved.")


# Define SQLite database
database_path = Path(__file__).with_name(
    "l14_personalized.sqlite"
)

# Initialize persistent memory
with SqliteSaver.from_conn_string(
    str(database_path)
) as memory:

    # Compile graph
    graph = builder.compile(
        checkpointer=memory
    )

    print("Personalized AI Learning Assistant")

    session_id = input(
        "Enter session ID: "
    ).strip()

    if not session_id:

        session_id = "default"

    # Configure persistent thread
    config = {
        "configurable": {
            "thread_id": session_id
        }
    }

    print("\nAvailable commands:")

    print("/profile - Display saved profile")

    print("/setprofile - Create or update profile")

    print("/clearprofile - Clear current profile")

    print("exit - Close application")

    # Conversation loop
    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        # Display saved user profile
        if user_input == "/profile":

            show_profile(graph, config)

            continue

        # Create or update user profile
        if user_input == "/setprofile":

            update_profile(graph, config)

            continue

        # Clear current profile
        if user_input == "/clearprofile":

            confirmation = input(
                "Clear user profile? (yes/no): "
            ).strip().lower()

            if confirmation == "yes":

                graph.update_state(
                    config,
                    values={
                        "profile": {}
                    },
                    as_node="chatbot"
                )

                print("Current profile cleared.")

            else:

                print("Operation cancelled.")

            continue

        # Execute personalized chatbot
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        print(
            "AI:",
            result["messages"][-1].content
        )