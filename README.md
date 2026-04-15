\# 📊 Transaction Volume Forecasting



\## 📌 Project Overview

This project predicts daily transaction volumes in a financial system using historical data and machine learning.



\---



\## 🎯 Objective

To build a forecasting model that can estimate future transaction volumes based on past patterns.



\---



\## 🛠️ Tools \& Technologies

\- Python

\- PySpark

\- Machine Learning (Linear Regression)

\- Matplotlib



\---



\## 📂 Dataset

The dataset contains:

\- Date

\- Day

\- Month

\- Transaction Volume



\---



\## ⚙️ Process Workflow



\### 1. Data Loading

Loaded CSV data into PySpark DataFrame.



\### 2. Data Cleaning

\- Removed null values

\- Converted date column to proper format



\### 3. Feature Engineering

Created:

\- Month

\- Weekday

\- Quarter



\### 4. Lag Feature (Key Improvement)

Added previous day transaction volume (`prev\_day`) to capture time dependency.



\---



\## 🤖 Model Used

Linear Regression



\---



\## 📈 Results



\### Before Improvement:

\- Model used only date-based features

\- Predictions were not accurate

\- Could not capture sudden changes



\### After Adding Lag Feature:

\- Predictions improved significantly

\- Model captured trends and fluctuations



\### Final Performance:

\- RMSE: \~ 20.5

\- R² Score: \~ 0.85



\---



\## 📊 Visualization

The model predictions closely follow actual transaction values after improvement.



\---



\## 🚀 Conclusion

Adding lag-based features improved model performance by capturing temporal patterns, making the forecasting more accurate.



\---



\## ▶️ How to Run



```bash

pip install -r requirements.txt

python src/main.py

```



\---



\## 📌 Future Improvements

\- Add multiple lag features (7-day, 30-day)

\- Try advanced models (Random Forest, LSTM)

\- Use larger datasets



