import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# Set device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"⚡ Using device: {device}")

# -------------------------------------------------------------
# 1. Data Preprocessing & Sequence Creation
# -------------------------------------------------------------
def load_and_preprocess_data(file_path: str, lookback: int = 30):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File '{file_path}' not found! Please check the file path.")

    print(f"📖 Loading dataset: {file_path}")
    df = pd.read_csv(file_path)

    # Clean and aggregate daily national/regional modal prices
    df["arrival_date"] = pd.to_datetime(df["arrival_date"])
    df = df.sort_values(by="arrival_date")

    # Group by date to get the average daily price across mandis
    daily_df = df.groupby("arrival_date")["modal_price"].mean().reset_index()

    # Scale modal prices between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(daily_df[["modal_price"]].values)

    # Save scaler for future predictions in bot.py
    joblib.dump(scaler, "scaler.pkl")
    print("💾 Saved feature scaler to 'scaler.pkl'")

    # Create 30-day sliding window sequences
    X, y = [], []
    for i in range(len(scaled_prices) - lookback):
        X.append(scaled_prices[i : i + lookback])
        y.append(scaled_prices[i + lookback])

    X = np.array(X)
    y = np.array(y)

    # Train/Test Split (80% Train, 20% Test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Convert to PyTorch Tensors
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    return train_loader, test_loader, scaler

# -------------------------------------------------------------
# 2. PyTorch LSTM Model Architecture
# -------------------------------------------------------------
class PriceLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super(PriceLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # Get output of the last time step
        return out

# -------------------------------------------------------------
# 3. Model Training Loop
# -------------------------------------------------------------
def train_model(train_loader, test_loader, epochs=50, learning_rate=0.001):
    model = PriceLSTM().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\n🚀 Starting LSTM Model Training...")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)

        train_loss /= len(train_loader.dataset)

        # Validation Loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                val_loss += loss.item() * batch_X.size(0)

        val_loss /= len(test_loader.dataset)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}] ── Train Loss (MSE): {train_loss:.6f} ── Val Loss: {val_loss:.6f}")

    # Save trained PyTorch model state
    model_save_path = "lstm_price_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"\n✅ Training Complete! Model saved to '{model_save_path}'")
    return model

# -------------------------------------------------------------
# 4. Entry Point Execution
# -------------------------------------------------------------
if __name__ == "__main__":
    # Specify which crop CSV file to train on (e.g., tomato)
    csv_file_path = "tomato_all_india_clean.csv"

    # 1. Load Data
    train_loader, test_loader, scaler = load_and_preprocess_data(csv_file_path, lookback=30)

    # 2. Train LSTM Model
    trained_model = train_model(train_loader, test_loader, epochs=50)