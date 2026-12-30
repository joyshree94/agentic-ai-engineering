import json
import requests

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

# 1. Define weather input schema
class WeatherInput(BaseModel):

    city: str = Field(
        min_length=2,
        description="City name, optionally including region"
    )

    country_code: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z]{2}$",
        description="Optional ISO country code, such as DE"
    )

# 2. Create weather API tool
@tool(args_schema=WeatherInput)
def get_current_weather(
    city: str,
    country_code: str | None = None
) -> str:
    """Retrieve current weather information for a city."""

    try:

        # 3. Geocoding API endpoint
        geocoding_url = (
            "https://geocoding-api.open-meteo.com/v1/search"
        )

        geocoding_params = {
            "name": city,
            "count": 1,
            "language": "en"
        }

        if country_code:
            geocoding_params["countryCode"] = country_code.upper()

        # 4. Send geocoding request
        location_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10
        )

        location_response.raise_for_status()

        location_data = location_response.json()

        # 5. Validate location results
        if not location_data.get("results"):
            return "Location not found."

        location = location_data["results"][0]

        latitude = location["latitude"]
        longitude = location["longitude"]

        # 6. Weather API endpoint
        weather_url = (
            "https://api.open-meteo.com/v1/forecast"
        )

        weather_params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "wind_speed_10m"
            ),
            "timezone": "auto",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh"
        }

        # 7. Retrieve current weather
        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10
        )

        weather_response.raise_for_status()

        weather_data = weather_response.json()

        current = weather_data["current"]

        # 8. Return structured tool output
        result = {
            "city": location["name"],
            "country": location.get("country"),
            "region": location.get("admin1"),
            "temperature": current.get("temperature_2m"),
            "humidity": current.get("relative_humidity_2m"),
            "wind_speed": current.get("wind_speed_10m"),
            "temperature_unit": "Celsius",
            "humidity_unit": "%",
            "wind_speed_unit": "km/h",
            "time": current.get("time"),
            "timezone": weather_data.get("timezone"),
            "source": "Open-Meteo"
        }

        return json.dumps(result, indent=2)

    # 9. Basic error handling
    except requests.exceptions.Timeout:
        return "Weather API request timed out."

    except requests.exceptions.RequestException:
        return "Unable to retrieve weather information."

    except (KeyError, TypeError, ValueError):
        return "Unexpected weather API response."

# 10. Initialize weather agent
def main():

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[get_current_weather],
        system_prompt=(
            "You are a weather information assistant. "
            "Use the weather tool to retrieve current weather. "
            "Include the resolved location and data timestamp. "
            "Do not invent weather information. "
            "If the API fails, explain that the information "
            "could not be retrieved."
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

# 11. Run the application
if __name__ == "__main__":
    main()