import asyncio
from dotenv import load_dotenv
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

# 2. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Summarize the customer feedback in one clear sentence."
    ),
    ("human", "{feedback}")
])

# 3. Create reusable chain
chain = prompt | llm | StrOutputParser()

# 4. Define multiple inputs
inputs = [
    {"feedback": "The food was excellent."},
    {"feedback": "The service was very slow."},
    {"feedback": "The staff were friendly and helpful."}
]


# 5. Synchronous batch execution
def run_batch():

    responses = chain.batch(
        inputs,
        config={"max_concurrency": 2}
    )

    for index, response in enumerate(responses, start=1):

        print(f"Review {index}: {response}")


# 6. Streaming execution
def run_stream():

    for chunk in chain.stream({
        "feedback": "The food was excellent, but the service was slow."
    }):

        print(chunk, end="", flush=True)

    print()


# 7. Asynchronous invocation
async def run_async_invoke():

    response = await chain.ainvoke(inputs[0])

    print(response)


# 8. Asynchronous batch execution
async def run_async_batch():

    responses = await chain.abatch(
        inputs,
        config={"max_concurrency": 2}
    )

    for index, response in enumerate(responses, start=1):

        print(f"Review {index}: {response}")


# 9. Asynchronous streaming
async def run_async_stream():

    async for chunk in chain.astream(inputs[0]):

        print(chunk, end="", flush=True)

    print()


# 10. Select execution method
print("1. Batch")
print("2. Streaming")
print("3. Async Invoke")
print("4. Async Batch")
print("5. Async Streaming")

choice = input("Select execution method: ")

# 11. Execute selected method
if choice == "1":

    run_batch()

elif choice == "2":

    run_stream()

elif choice == "3":

    asyncio.run(run_async_invoke())

elif choice == "4":

    asyncio.run(run_async_batch())

elif choice == "5":

    asyncio.run(run_async_stream())

else:

    print("Invalid choice.")