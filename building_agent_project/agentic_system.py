import json

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain.agents import create_agent

# Load environment variables
load_dotenv()

# ==========================================
# 1. INITIALIZE LLM
# ==========================================

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

parser = StrOutputParser()

# ==========================================
# 2. TOOL USE DESIGN PATTERN
# ==========================================

# Simulated database
orders = {
    "1001": "Shipped",
    "1002": "Delivered",
    "1003": "Processing"
}

@tool
def get_order_status(order_id: str) -> str:
    """Retrieve order status using the order ID."""

    return orders.get(order_id, "Order not found.")


@tool
def get_return_policy() -> str:
    """Retrieve the company's return policy."""

    return "Products can be returned within 30 days of delivery."


# ==========================================
# 3. MULTI-AGENT COLLABORATION
# ==========================================

# Create Order Agent
order_agent = create_agent(
    model=llm,
    tools=[get_order_status],
    system_prompt=(
        "You are an order management specialist. "
        "Use the available tool to retrieve order status. "
        "Never invent order information."
    )
)

# Create Policy Agent
policy_agent = create_agent(
    model=llm,
    tools=[get_return_policy],
    system_prompt=(
        "You are a company policy specialist. "
        "Retrieve the return policy using the available tool. "
        "Do not guarantee return eligibility "
        "without sufficient information."
    )
)

# Make Order Agent available as a tool
@tool
def ask_order_agent(question: str) -> str:
    """Delegate order status questions to the order agent."""

    print("\n[Order Agent Activated]")

    result = order_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 12}
    )

    answer = str(result["messages"][-1].content)

    print(answer)

    return answer


# Make Policy Agent available as a tool
@tool
def ask_policy_agent(question: str) -> str:
    """Delegate company policy questions to the policy agent."""

    print("\n[Policy Agent Activated]")

    result = policy_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 12}
    )

    answer = str(result["messages"][-1].content)

    print(answer)

    return answer


# Create Supervisor Agent
supervisor_agent = create_agent(
    model=llm,
    tools=[
        ask_order_agent,
        ask_policy_agent
    ],
    system_prompt=(
        "You are a customer support supervisor. "
        "Execute the assigned task by delegating "
        "to the appropriate specialist when needed. "
        "Use only verified information. "
        "Do not invent customer details or approve refunds."
    )
)

# ==========================================
# 4. PLANNING DESIGN PATTERN
# ==========================================

# Define structured plan schema
class TaskPlan(BaseModel):

    steps: list[str] = Field(
        description="Ordered list of one to three relevant tasks"
    )


# Create planning prompt
planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a customer support task planner. "
        "Break the customer request into one to three "
        "necessary and actionable tasks. "
        "Include order lookup or policy lookup when relevant. "
        "Do not include unnecessary tasks."
    ),
    ("human", "{question}")
])

# Create structured planning chain
planner_chain = (
    planner_prompt
    | llm.with_structured_output(
        TaskPlan,
        method="json_schema"
    )
)

# ==========================================
# 5. RESPONSE GENERATION
# ==========================================

response_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a professional customer support assistant. "
        "Combine the completed task results into one "
        "accurate, helpful and empathetic response. "
        "Clearly identify any missing information."
    ),
    (
        "human",
        "Customer question: {question}\n"
        "Task results: {results}"
    )
])

response_chain = response_prompt | llm | parser

# ==========================================
# 6. REFLECTION DESIGN PATTERN
# ==========================================

reflection_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a customer support quality reviewer. "
        "Evaluate the generated response for accuracy, "
        "professionalism, empathy and completeness. "
        "Compare its factual claims against the task results. "
        "Identify unsupported claims and suggest improvements."
    ),
    (
        "human",
        "Customer question: {question}\n"
        "Task results: {results}\n"
        "Generated response: {draft}"
    )
])

reflection_chain = reflection_prompt | llm | parser

# ==========================================
# 7. RESPONSE REFINEMENT
# ==========================================

refinement_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Improve the customer response using the evaluation. "
        "Preserve verified information from the task results. "
        "Remove unsupported claims. "
        "Do not invent facts or promise unperformed actions."
    ),
    (
        "human",
        "Customer question: {question}\n"
        "Task results: {results}\n"
        "Original response: {draft}\n"
        "Evaluation: {reflection}"
    )
])

refinement_chain = refinement_prompt | llm | parser

# ==========================================
# 8. RECEIVE CUSTOMER REQUEST
# ==========================================

question = input("Enter your question: ").strip()

if not question:
    raise ValueError("Question cannot be empty.")

# ==========================================
# 9. GENERATE PLAN
# ==========================================

plan = planner_chain.invoke({
    "question": question
})

# Validate task count
if not 1 <= len(plan.steps) <= 3:
    raise ValueError("Expected a plan containing 1 to 3 tasks.")

print("\n--- GENERATED PLAN ---")

for index, task in enumerate(plan.steps, start=1):
    print(f"Task {index}: {task}")

# ==========================================
# 10. EXECUTE PLANNED TASKS
# ==========================================

results = []

for index, task in enumerate(plan.steps, start=1):

    print(f"\n--- EXECUTING TASK {index} ---")
    print(task)

    task_input = (
        f"Original question: {question}\n"
        f"Current task: {task}\n"
        f"Previous results: {json.dumps(results)}"
    )

    result = supervisor_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": task_input
                }
            ]
        },
        config={"recursion_limit": 20}
    )

    answer = str(result["messages"][-1].content)

    results.append({
        "task": task,
        "result": answer
    })

    print("\nTask result:")
    print(answer)

# Convert task results to JSON text
results_json = json.dumps(results, indent=2)

# ==========================================
# 11. GENERATE INITIAL RESPONSE
# ==========================================

draft = response_chain.invoke({
    "question": question,
    "results": results_json
})

print("\n--- INITIAL RESPONSE ---")
print(draft)

# ==========================================
# 12. REFLECT ON RESPONSE
# ==========================================

reflection = reflection_chain.invoke({
    "question": question,
    "results": results_json,
    "draft": draft
})

print("\n--- REFLECTION ---")
print(reflection)

# ==========================================
# 13. GENERATE FINAL RESPONSE
# ==========================================

final_response = refinement_chain.invoke({
    "question": question,
    "results": results_json,
    "draft": draft,
    "reflection": reflection
})

print("\n--- FINAL IMPROVED RESPONSE ---")
print(final_response)