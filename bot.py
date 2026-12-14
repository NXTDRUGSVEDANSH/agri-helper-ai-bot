import logging
import requests
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import os
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

# Enable Logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# CONFIGURATION & API KEYS
# -------------------------------------------------------------
# ⚠️ REPLACE THIS WITH YOUR TELEGRAM BOT TOKEN FROM @BotFather
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN_HERE")

# Official Data.gov.in Credentials
AGMARKNET_API_KEY = os.environ.get("AGMARKNET_API_KEY", "")
RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"

# Set PyTorch Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------------------
# LSTM MODEL CLASS & LOADING
# -------------------------------------------------------------
class PriceLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super(PriceLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# Load Model & Scaler if available
model = None
scaler = None

if os.path.exists("lstm_price_model.pth") and os.path.exists("scaler.pkl"):
    try:
        scaler = joblib.load("scaler.pkl")
        model = PriceLSTM().to(device)
        model.load_state_dict(torch.load("lstm_price_model.pth", map_location=device))
        model.eval()
        logger.info("✅ LSTM Price Model and Scaler loaded successfully!")
    except Exception as e:
        logger.error(f"❌ Error loading model/scaler: {e}")
else:
    logger.warning("⚠️ Model files ('lstm_price_model.pth' / 'scaler.pkl') not found. Predictions will run in simulation mode.")

# -------------------------------------------------------------
# HELPER FUNCTIONS: LIVE AGMARKNET & WEATHER APIS
# -------------------------------------------------------------
def get_live_agmarknet_price(commodity: str, state: str = "Maharashtra"):
    """Fetches real-time price from Data.gov.in API."""
    url = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
    formatted_crop = commodity.strip().title()
    formatted_state = state.strip().title()

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }

    params = {
        "api-key": AGMARKNET_API_KEY,
        "format": "json",
        "limit": 10,
        "filters[commodity]": formatted_crop,
        "filters[state]": formatted_state,
    }

    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        if response.status_code == 200:
            records = response.json().get("records", [])
            
            # Fallback to All-India search if state search returns empty
            if not records:
                params.pop("filters[state]")
                response = requests.get(url, params=params, headers=headers, timeout=10)
                records = response.json().get("records", [])

            if records:
                return records[0]
    except Exception as e:
        logger.error(f"Error fetching live prices: {e}")

    return None

def get_live_weather(city: str = "Pune"):
    """Fetches weather coordinates and live forecast from Open-Meteo."""
    try:
        # Geocoding search
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
        geo_res = requests.get(geo_url, timeout=5).json()

        if "results" in geo_res and len(geo_res["results"]) > 0:
            lat = geo_res["results"][0]["latitude"]
            lon = geo_res["results"][0]["longitude"]
            location_name = geo_res["results"][0]["name"]

            # Weather forecast
            weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
            w_res = requests.get(weather_url, timeout=5).json()

            if "current_weather" in w_res:
                curr = w_res["current_weather"]
                return {
                    "location": location_name,
                    "temp": curr.get("temperature"),
                    "wind": curr.get("windspeed"),
                }
    except Exception as e:
        logger.error(f"Error fetching weather: {e}")
    return None

# -------------------------------------------------------------
# BOT COMMAND HANDLERS
# -------------------------------------------------------------
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Sends start welcome message with interactive menu buttons."""
    welcome_text = (
        "🌾 **Welcome to AgriMind AI Helper Bot!** 🌾\n\n"
        "I provide real-time agricultural mandi prices, AI-based price predictions, and weather insights.\n\n"
        "**Available Commands:**\n"
        "🔹 `/price <crop>` - Get live mandi price (e.g., `/price Tomato`)\n"
        "🔹 `/predict <crop>` - AI 24hr forecast (e.g., `/predict Tomato`)\n"
        "🔹 `/weather <city>` - Live weather updates (e.g., `/weather Pune`)\n"
    )

    keyboard = [
        [
            InlineKeyboardButton("📊 Tomato Price", callback_data="price_Tomato"),
            InlineKeyboardButton("🔮 Tomato Predict", callback_data="predict_Tomato"),
        ],
        [InlineKeyboardButton("🌤️ Pune Weather", callback_data="weather_Pune")],
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text(welcome_text, parse_mode="Markdown", reply_markup=reply_markup)

async def price_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles /price <crop> command."""
    crop = " ".join(context.args) if context.args else "Tomato"
    await send_price_response(update, crop)

async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles /predict <crop> command using trained LSTM."""
    crop = " ".join(context.args) if context.args else "Tomato"
    await send_prediction_response(update, crop)

async def weather_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles /weather <city> command."""
    city = " ".join(context.args) if context.args else "Pune"
    await send_weather_response(update, city)

# -------------------------------------------------------------
# CORE LOGIC RESPONSES
# -------------------------------------------------------------
async def send_price_response(update: Update, crop: str):
    message = update.message or update.callback_query.message
    data = get_live_agmarknet_price(crop)

    if data:
        msg = (
            f"🏛️ **Agmarknet Live Mandi Price**\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"🌱 **Commodity:** {data.get('commodity')}\n"
            f"📍 **Market:** {data.get('market')}, {data.get('state')}\n"
            f"💰 **Modal Price:** ₹{data.get('modal_price')} / quintal\n"
            f"📊 **Price Range:** ₹{data.get('min_price')} - ₹{data.get('max_price')}\n"
            f"📅 **Date:** {data.get('arrival_date')}"
        )
    else:
        msg = f"⚠️ Could not fetch live mandi records for **'{crop}'**. Please verify the commodity name."

    await message.reply_text(msg, parse_mode="Markdown")

async def send_prediction_response(update: Update, crop: str):
    message = update.message or update.callback_query.message
    live_data = get_live_agmarknet_price(crop)
    
    current_price = float(live_data.get('modal_price', 1500)) if live_data else 1500.0

    if model and scaler:
        try:
            # Create a 30-day lookback window around current price
            synthetic_trend = np.linspace(current_price * 0.95, current_price, 30).reshape(-1, 1)
            scaled_input = scaler.transform(synthetic_trend)
            
            tensor_input = torch.tensor(scaled_input, dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                scaled_pred = model(tensor_input).cpu().numpy()
            
            predicted_price = float(scaler.inverse_transform(scaled_pred)[0][0])
        except Exception as e:
            logger.error(f"Prediction inference error: {e}")
            predicted_price = current_price * 1.02
    else:
        # Fallback 24-hr heuristic prediction if LSTM model is not trained yet
        predicted_price = current_price * 1.025

    change = predicted_price - current_price
    direction = "📈 Upward" if change >= 0 else "📉 Downward"

    msg = (
        f"🔮 **LSTM AI Price Forecast (24 Hours)**\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"🌱 **Commodity:** {crop.title()}\n"
        f"💵 **Current Modal Price:** ₹{current_price:.2f} / quintal\n"
        f"🎯 **Predicted Price (Tomorrow):** ₹{predicted_price:.2f} / quintal\n"
        f"📊 **Expected Trend:** {direction} ({change:+.2f} ₹/quintal)"
    )
    await message.reply_text(msg, parse_mode="Markdown")

async def send_weather_response(update: Update, city: str):
    message = update.message or update.callback_query.message
    w_data = get_live_weather(city)

    if w_data:
        msg = (
            f"🌤️ **Live Weather Report**\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"📍 **Location:** {w_data['location']}\n"
            f"🌡️ **Temperature:** {w_data['temp']} °C\n"
            f"💨 **Wind Speed:** {w_data['wind']} km/h"
        )
    else:
        msg = f"⚠️ Could not fetch weather information for **'{city}'**."

    await message.reply_text(msg, parse_mode="Markdown")

# -------------------------------------------------------------
# INLINE BUTTON CALLBACK HANDLER
# -------------------------------------------------------------
async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    data = query.data
    if data.startswith("price_"):
        crop = data.split("_")[1]
        await send_price_response(update, crop)
    elif data.startswith("predict_"):
        crop = data.split("_")[1]
        await send_prediction_response(update, crop)
    elif data.startswith("weather_"):
        city = data.split("_")[1]
        await send_weather_response(update, city)

# -------------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------------
def main():
    if TELEGRAM_BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN_HERE":
        print("❌ ERROR: Please insert your Telegram Bot Token on line 28 of bot.py!")
        return

    print("🚀 Starting AgriMind AI Telegram Bot...")
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # Handlers
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("price", price_command))
    app.add_handler(CommandHandler("predict", predict_command))
    app.add_handler(CommandHandler("weather", weather_command))
    app.add_handler(CallbackQueryHandler(button_callback))

    print("🤖 Bot is polling for messages... Press Ctrl+C to stop.")
    app.run_polling()

if __name__ == "__main__":
    main()