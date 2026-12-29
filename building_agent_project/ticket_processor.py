import json
from typing import Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define structured ticket schema
class SupportTicket(BaseModel):

    customer_name: str | None

    category: Literal[
        "billing", "technical", "general"
    ]

    priority: Literal[
        "low", "medium", "high"
    ]

    summary: str


# 3. Create structured LLM
structured_llm = llm.with_structured_output(
    SupportTicket,
    method="json_schema",
    strict=True
)

# 4. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Extract customer support ticket information. "
        "Classify the issue as billing, technical or general. "
        "Use high priority for serious service disruptions, "
        "medium for problems requiring resolution, "
        "and low for routine questions. "
        "Use null if the customer name is missing."
    ),
    ("human", "{complaint}")
])

# 5. Create LCEL chain
chain = prompt | structured_llm

# 6. Define ticket routing function
def route_ticket(category: str, priority: str) -> dict:
    """Determine the appropriate customer support department."""

    departments = {
        "billing": "Billing Department",
        "technical": "Technical Support",
        "general": "General Customer Support"
    }

    return {
        "department": departments[category],
        "priority": priority,
        "status": "simulated"
    }


# 7. Bind routing function to LLM
llm_with_tools = llm.bind_tools(
    [route_ticket],
    tool_choice="route_ticket",
    strict=True
)

# 8. Receive customer complaint
complaint = input("Enter customer complaint: ")

# 9. Extract structured ticket information
ticket = chain.invoke({
    "complaint": complaint
})

print("\nExtracted ticket:")
print(ticket.model_dump_json(indent=4))

# 10. Request function call
response = llm_with_tools.invoke([
    SystemMessage(
        content="Route the ticket using its exact category and priority."
    ),
    HumanMessage(
        content=ticket.model_dump_json()
    )
])

# 11. Verify and execute function call
if len(response.tool_calls) == 1:

    tool_call = response.tool_calls[0]

    expected_arguments = {
        "category": ticket.category,
        "priority": ticket.priority
    }

    if (
        tool_call["name"] == "route_ticket"
        and tool_call["args"] == expected_arguments
    ):

        routing_result = route_ticket(**tool_call["args"])

        # 12. Combine all structured information
        final_result = ticket.model_dump()

        final_result["routing"] = routing_result

        print("\nFinal ticket:")
        print(json.dumps(final_result, indent=4))

    else:
        print("Invalid routing request.")

else:
    print("Expected exactly one routing function call.")