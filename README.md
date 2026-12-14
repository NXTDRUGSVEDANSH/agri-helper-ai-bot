# AgriHelper AI Bot

A Telegram bot for Indian farmers and traders: live mandi prices from the
Agmarknet / data.gov.in feed, an LSTM price forecast, and a weather lookup —
all from a chat window, no app to install.

## Commands

| Command | What it does |
|---|---|
| `/start` | Register and show the crop keyboard |
| `/price <crop>` | Latest mandi price for the crop, from the Agmarknet API |
| `/predict <crop>` | LSTM forecast of the next price points |
| `/weather <place>` | Current conditions for the named location |

## Crops covered

Wheat, onion, potato, tomato and maize. Each ships with a cleaned all-India
price history (`*_all_india_clean.csv`) used to train the forecaster.

## The forecast model

`train_lstm.py` fits a PyTorch LSTM per crop on the min-max-scaled price
series, saving the model and its scaler with `joblib` so the bot can load
them without a training dependency at runtime. CUDA is used when present,
otherwise CPU.

## Running it

```bash
pip install python-telegram-bot requests pandas torch scikit-learn joblib

cp .env.example .env     # then fill in your two keys
export $(grep -v '^#' .env | xargs)

python train_lstm.py     # once, to build the per-crop models
python bot.py
```

Two credentials are needed, both free:

- `TELEGRAM_BOT_TOKEN` — from [@BotFather](https://t.me/BotFather)
- `AGMARKNET_API_KEY` — from [data.gov.in](https://data.gov.in/)

Both are read from the environment. Nothing secret is stored in the
repository, and `.gitignore` keeps it that way.

## Layout

```
bot.py            handlers, keyboard, API calls
services.py       Agmarknet and weather client code
download.py       pulls and cleans the raw price series
train_lstm.py     per-crop LSTM training
*_all_india_clean.csv   cleaned price histories
```
