import requests

# -------------------------------------------------------------
# 1. Open-Meteo Weather API Integration
# -------------------------------------------------------------
def get_weather(latitude: float = 18.5204, longitude: float = 73.8567) -> dict:
    """
    Fetches real-time weather from Open-Meteo for given coordinates.
    Default coordinates: Pune, India (18.5204, 73.8567)
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": ["temperature_2m", "relative_humidity_2m", "rain", "wind_speed_10m"],
        "timezone": "auto"
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        current = data.get("current", {})
        return {
            "temperature": current.get("temperature_2m"),
            "humidity": current.get("relative_humidity_2m"),
            "rain": current.get("rain"),
            "wind_speed": current.get("wind_speed_10m")
        }
    except Exception as e:
        print(f"Error fetching weather: {e}")
        return None


# -------------------------------------------------------------
# 2. Agmarknet Market Prices API (via Data.gov.in)
# -------------------------------------------------------------
def get_mandi_prices(commodity: str = "Tomato", state: str = "Maharashtra", limit: int = 5) -> list:
    """
    Fetches daily wholesale prices from Agmarknet platform via Data.gov.in API.
    To use in production, register for a free API key at https://data.gov.in
    """
    # Note: Replace 'YOUR_DATA_GOV_IN_API_KEY...` with your actual Data.gov.in API Key
    API_KEY = "YOUR_DATA_GOV_IN_API_KEY"
    RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"  # Agmarknet Daily Price Resource ID
    
    url = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": limit,
        "filters[state]": state,
        "filters[commodity]": commodity
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        records = response.json().get("records", [])
        
        results = []
        for r in records:
            results.append({
                "market": r.get("market"),
                "district": r.get("district"),
                "commodity": r.get("commodity"),
                "modal_price": r.get("modal_price"), # Price per Quintal (in INR)
                "min_price": r.get("min_price"),
                "max_price": r.get("max_price"),
                "date": r.get("arrival_date")
            })
        return results
    except Exception as e:
        print(f"Error fetching mandi prices: {e}")
        return []