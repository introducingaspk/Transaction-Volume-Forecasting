import pandas as pd
import numpy as np

# Generate date range (365 days)
dates = pd.date_range(start="2023-01-01", periods=365)

data = []

for i, date in enumerate(dates):
    # Create realistic pattern
    base = 200
    trend = i * 0.2                      # slight growth
    season = 50 * np.sin(2 * np.pi * i / 30)  # monthly pattern
    noise = np.random.randint(-20, 20)   # randomness
    
    transactions = int(base + trend + season + noise)
    
    data.append([
        date.strftime("%Y-%m-%d"),
        date.strftime("%A"),
        date.month,
        transactions
    ])

# Create DataFrame
df = pd.DataFrame(data, columns=["date", "day", "month", "transaction_volume"])

# Save CSV
df.to_csv("data/transactions_365.csv", index=False)

print("✅ Dataset created: data/transactions_365.csv")