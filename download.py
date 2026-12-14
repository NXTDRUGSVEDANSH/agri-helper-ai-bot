import os
import requests
import pandas as pd
import time

# 🔑 Active Data.gov.in API Key
API_KEY = os.environ.get("AGMARKNET_API_KEY", "")
RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"

def fetch_all_india_gov_data(commodity: str, target_records: int = 500) -> None:
    """
    Downloads real Agmarknet government records across ALL STATES in India.
    Uses light batching (25 records/request) to prevent server read timeouts.
    """
    url = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
    formatted_commodity = commodity.strip().title()
    all_records = []
    
    print(f"\n🇮🇳 Fetching All-India records for '{formatted_commodity}'...")

    # Smaller batch size keeps the nationwide database query fast
    batch_size = 25
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }

    for offset in range(0, target_records, batch_size):
        params = {
            "api-key": API_KEY,
            "format": "json",
            "limit": batch_size,
            "offset": offset,
            "filters[commodity]": formatted_commodity,
        }
        
        # Retry logic per batch
        success = False
        for attempt in range(1, 4):
            try:
                response = requests.get(url, params=params, headers=headers, timeout=25)
                
                if response.status_code == 200:
                    records = response.json().get("records", [])
                    if not records:
                        print("   └─ No more national records available.")
                        success = True
                        break
                    
                    all_records.extend(records)
                    print(f"   ├─ Retrieved {len(all_records)} / {target_records} records across India...")
                    success = True
                    break
                elif response.status_code == 403:
                    print("   ❌ HTTP 403 Forbidden: API key invalid or rate-limited.")
                    break
                else:
                    print(f"   ⚠️ Server status {response.status_code}. Retrying ({attempt}/3)...")
                    time.sleep(1)

            except requests.exceptions.RequestException as e:
                print(f"   ⚠️ Timeout or connection issue ({e}). Retrying ({attempt}/3)...")
                time.sleep(2)

        if not success:
            print("   ❌ Skipping to next crop due to persistent connection delays.")
            break

        time.sleep(0.4)  # Prevent hitting rate limits

    df = pd.DataFrame(all_records)

    if df.empty:
        print(f"⚠️ No data retrieved for '{formatted_commodity}'.")
        return

    # Clean & Save Data
    print("🧹 Cleaning nationwide records...")
    df = df.drop_duplicates()

    for col in ["modal_price", "min_price", "max_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["modal_price", "arrival_date"])
    df["arrival_date"] = pd.to_datetime(df["arrival_date"], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["arrival_date"]).sort_values(by="arrival_date", ascending=True)

    output_filename = f"{formatted_commodity.lower()}_all_india_clean.csv"
    df.to_csv(output_filename, index=False)

    print(f"✅ Saved {len(df)} authentic All-India records to '{output_filename}'")


if __name__ == "__main__":
    crops = ["Tomato", "Potato", "Onion", "Maize", "Wheat"]

    print("🚀 Extracting All-India Agmarknet Historical Data...")
    
    for crop in crops:
        fetch_all_india_gov_data(commodity=crop, target_records=500)

    print("\n🎉 All nationwide CSV downloads complete!")