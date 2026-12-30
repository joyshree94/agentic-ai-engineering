from langchain_core.tools import tool


# 1. Addition tool
@tool
def add(a: int, b: int) -> int:
    """Add two integers and return their sum."""
    return a + b


# 2. Subtraction tool
@tool
def subtract(a: int, b: int) -> int:
    """Subtract the second integer from the first."""
    return a - b


# 3. Multiplication tool
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


# 4. Division tool
@tool
def divide(a: float, b: float) -> float | str:
    """Divide the first number by the second."""

    if b == 0:
        return "Error: Cannot divide by zero."

    return a / b


# 5. Test tools independently
if __name__ == "__main__":

    print("Addition:", add.invoke({"a": 10, "b": 5}))

    print("Subtraction:", subtract.invoke({"a": 10, "b": 5}))

    print("Multiplication:", multiply.invoke({"a": 10, "b": 5}))

    print("Division:", divide.invoke({"a": 10, "b": 5}))

    print("Division by zero:", divide.invoke({"a": 10, "b": 0}))