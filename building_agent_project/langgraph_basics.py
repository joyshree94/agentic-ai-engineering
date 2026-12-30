from typing_extensions import TypedDict, NotRequired
from langgraph.graph import StateGraph, START, END


# 1. Define shared graph state
class TextState(TypedDict):

    text: str
    cleaned_text: NotRequired[str]
    word_count: NotRequired[int]
    report: NotRequired[str]


# 2. Define the first node
def clean_text(state: TextState):

    cleaned = " ".join(
        state["text"].lower().split()
    )

    return {
        "cleaned_text": cleaned
    }


# 3. Define the second node
def count_words(state: TextState):

    count = len(state["cleaned_text"].split())

    return {
        "word_count": count
    }


# 4. Define the third node
def generate_report(state: TextState):

    report = (
        f"Processed text: {state['cleaned_text']}\n"
        f"Total words: {state['word_count']}"
    )

    return {
        "report": report
    }


# 5. Create the graph builder
workflow = StateGraph(TextState)


# 6. Register nodes
workflow.add_node("clean_text", clean_text)

workflow.add_node("count_words", count_words)

workflow.add_node("generate_report", generate_report)


# 7. Connect nodes with edges
workflow.add_edge(START, "clean_text")

workflow.add_edge("clean_text", "count_words")

workflow.add_edge("count_words", "generate_report")

workflow.add_edge("generate_report", END)


# 8. Compile the graph
app = workflow.compile()


# 9. Execute the graph
if __name__ == "__main__":

    user_input = input("Enter your text: ")

    result = app.invoke({
        "text": user_input
    })

    print("\n--- FINAL STATE ---")
    print(result)

    print("\n--- FINAL REPORT ---")
    print(result["report"])