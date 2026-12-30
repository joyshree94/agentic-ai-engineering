import json
import requests

from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.tools import StructuredTool

from structured_tools import temperature_tool


# 1. Define supported cities and coordinates
CITIES = {
    "Berlin": (52.52, 13.41),
    "Weimar": (50.98, 11.33),
    "London": (51.51, -0.13),
    "Dhaka": (23.81, 90.41)
}


# 2. Define input schema
class WeatherInput(BaseModel):

    city: Literal[
        "Berlin",
        "Weimar",
        "London",
        "Dhaka"
    ] = Field(
        description="City whose current temperature is requested"
    )


# 3. Define a normal Python API function
def get_current_temperature(city: str) -> dict:

    if city not in CITIES:
        return {
            "success": False,
            "error": "Unsupported city."
        }

    latitude, longitude = CITIES[city]

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m",
        "temperature_unit": "celsius",
        "timezone": "auto"
    }

    # Retrieve API data
    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

    except requests.RequestException:

        return {
            "success": False,
            "error": "Unable to retrieve weather information."
        }

    # Process API response
    try:

        data = response.json()

        current = data["current"]

        temperature = current["temperature_2m"]

        if not isinstance(temperature, (int, float)):
            raise ValueError("Invalid temperature.")

        return {
            "success": True,
            "city": city,
            "temperature_celsius": temperature,
            "time": current["time"],
            "timezone": data["timezone"],
            "source": "Open-Meteo"
        }

    except (KeyError, ValueError, TypeError):

        return {
            "success": False,
            "error": "Unexpected API response."
        }


# 4. Convert the API function into a LangChain tool
weather_tool = StructuredTool.from_function(

    func=get_current_temperature,

    name="get_current_temperature",

    description=(
        "Retrieve the current temperature in Celsius "
        "for Berlin, Weimar, London or Dhaka."
    ),

    args_schema=WeatherInput
)


# 5. Combine weather and conversion tools
def get_weather_report(city):

    # Execute weather tool
    weather_result = weather_tool.invoke({
        "city": city
    })

    print("\n--- WEATHER TOOL RESULT ---")

    print(json.dumps(weather_result, indent=4))

    if not weather_result["success"]:

        print("Error:", weather_result["error"])
        return

    # Extract temperature from API result
    celsius = weather_result["temperature_celsius"]

    # Execute temperature conversion tool
    fahrenheit = temperature_tool.invoke({
        "celsius": celsius
    })

    print("\n--- FINAL WEATHER REPORT ---")

    print("City:", city)
    print("Celsius:", celsius)
    print("Fahrenheit:", fahrenheit)
    print("Source:", weather_result["source"])


# 6. Start the application
if __name__ == "__main__":

    city = input(
        "Enter city (Berlin, Weimar, London, Dhaka): "
    ).strip().title()

    try:

        get_weather_report(city)

    except ValidationError:

        print("Error: Please enter a supported city.")