import json
import time
import requests

from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

# 1. Predefined city coordinates
cities = {
    "Berlin": (52.52, 13.41),
    "Weimar": (50.98, 11.33),
    "Dhaka": (23.81, 90.41),
    "London": (51.51, -0.13)
}

MAX_ATTEMPTS = 3

# 2. Define input schema
class WeatherInput(BaseModel):

    city: Literal[
        "Berlin", "Weimar", "Dhaka", "London"
    ] = Field(
        description="A supported city name"
    )

# 3. Define standardized error response
def error_result(code, message, attempts=0):

    return json.dumps({
        "ok": False,
        "error": code,
        "message": message,
        "attempts": attempts
    })

# 4. Create reliable weather tool
@tool(args_schema=WeatherInput)
def get_reliable_weather(city: str) -> str:
    """Retrieve current temperature with limited automatic retries."""

    latitude, longitude = cities[city]

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m",
        "temperature_unit": "celsius",
        "timezone": "auto"
    }

    # 5. Execute bounded retry loop
    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:

            print(f"API attempt: {attempt}")

            response = requests.get(
                url,
                params=params,
                timeout=5
            )

            response.raise_for_status()

        # 6. Handle temporary network failures
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError
        ):

            reason = "Temporary network failure."

        # 7. Handle HTTP errors
        except requests.exceptions.HTTPError as error:

            status = error.response.status_code

            if status == 429:

                return error_result(
                    "rate_limit",
                    "API rate limit reached. Try again later.",
                    attempt
                )

            if status not in [500, 502, 503, 504]:

                return error_result(
                    "http_error",
                    f"HTTP request failed with status {status}.",
                    attempt
                )

            reason = f"Temporary server error: {status}."

        # 8. Handle other request errors
        except requests.exceptions.RequestException:

            return error_result(
                "request_error",
                "Unable to complete the API request.",
                attempt
            )

        # 9. Validate successful response
        else:

            try:

                data = response.json()

                current = data["current"]

                temperature = current["temperature_2m"]
                timestamp = current["time"]

                if type(temperature) not in (int, float):
                    raise ValueError("Invalid temperature.")

                if not isinstance(timestamp, str):
                    raise ValueError("Invalid timestamp.")

                return json.dumps({
                    "ok": True,
                    "city": city,
                    "temperature": temperature,
                    "unit": "Celsius",
                    "time": timestamp,
                    "timezone": data.get("timezone"),
                    "source": "Open-Meteo",
                    "attempts": attempt
                })

            except (KeyError, TypeError, ValueError):

                return error_result(
                    "invalid_response",
                    "Unexpected weather response.",
                    attempt
                )

        # 10. Stop when maximum attempts are reached
        if attempt == MAX_ATTEMPTS:

            return error_result(
                "retry_exhausted",
                reason,
                attempt
            )

        # 11. Exponential backoff
        delay = 2 ** (attempt - 1)

        print(f"Retrying in {delay} second(s)...")

        time.sleep(delay)


# 12. Handle Pydantic validation errors
get_reliable_weather.handle_validation_error = error_result(
    "invalid_input",
    "Choose Berlin, Weimar, Dhaka or London."
)

# 13. Initialize AI agent
def main():

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[get_reliable_weather],
        system_prompt=(
            "You are a weather assistant. "
            "Use the available weather tool. "
            "If ok is false, explain the error clearly. "
            "Do not invent weather information or repeatedly "
            "retry a failed tool call. "
            "Report the data timestamp when available."
        )
    )

    question = input("Enter your weather question: ").strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    response = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config={"recursion_limit": 15}
    )

    print("\n--- FINAL RESPONSE ---")
    print(response["messages"][-1].content)

# 14. Run application
if __name__ == "__main__":
    main()