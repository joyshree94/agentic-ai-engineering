import json

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 2. Define structured plan schema
class TaskPlan(BaseModel):

    steps: list[str] = Field(
        description="Ordered list of three to five actionable tasks"
    )

# 3. Create structured LLM for planning
structured_llm = llm.with_structured_output(
    TaskPlan,
    method="json_schema"
)

# 4. Create planner prompt
planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert task planner. "
        "Break the user's goal into three to five "
        "clear, actionable and logically ordered tasks."
    ),
    ("human", "{goal}")
])

# 5. Create executor prompt
executor_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a task execution assistant. "
        "Complete the current task using the original goal "
        "and the results of previous tasks. "
        "Do not invent facts or claim external actions "
        "have been performed."
    ),
    (
        "human",
        "Overall goal: {goal}\n"
        "Current task: {task}\n"
        "Previous results: {previous_results}"
    )
])

# 6. Create final synthesis prompt
final_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Combine the completed task results into "
        "a clear, organized and comprehensive final report."
    ),
    (
        "human",
        "Original goal: {goal}\n"
        "Task results: {results}"
    )
])

# 7. Create LCEL chains
planner_chain = planner_prompt | structured_llm

executor_chain = executor_prompt | llm | StrOutputParser()

final_chain = final_prompt | llm | StrOutputParser()

# 8. Receive user goal
goal = input("Enter your goal: ").strip()

if not goal:
    raise ValueError("Goal cannot be empty.")

# 9. Generate structured plan
plan = planner_chain.invoke({
    "goal": goal
})

# Validate number of tasks
if not 3 <= len(plan.steps) <= 5:
    raise ValueError("Expected a plan containing 3 to 5 tasks.")

print("\n--- GENERATED PLAN ---")

for index, task in enumerate(plan.steps, start=1):
    print(f"Task {index}: {task}")

# 10. Store task results
results = []

# 11. Execute each task sequentially
for index, task in enumerate(plan.steps, start=1):

    print(f"\n--- EXECUTING TASK {index} ---")
    print(task)

    result = executor_chain.invoke({
        "goal": goal,
        "task": task,
        "previous_results": json.dumps(results, indent=2)
    })

    results.append({
        "task": task,
        "result": result
    })

    print(result)

# 12. Generate final report
final_response = final_chain.invoke({
    "goal": goal,
    "results": json.dumps(results, indent=2)
})

# 13. Display final response
print("\n--- FINAL REPORT ---")
print(final_response)