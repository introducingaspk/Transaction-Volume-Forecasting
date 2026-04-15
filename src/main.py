from pyspark.sql import SparkSession
from pyspark.sql.functions import to_date, month, dayofweek, quarter, col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
import matplotlib.pyplot as plt

# -------------------------------
# 1. Start Spark Session
# -------------------------------
spark = SparkSession.builder \
    .appName("TransactionForecast") \
    .master("local[*]") \
    .config("spark.driver.host", "127.0.0.1") \
    .getOrCreate()

# -------------------------------
# 2. Load CSV Data
# -------------------------------
df = spark.read.csv("data/transactions_365.csv", header=True, inferSchema=True)


print("Initial Data:")
df.show(5)

# -------------------------------
# 3. Data Cleaning
# -------------------------------
df = df.dropna()

# Convert date column to proper format
from pyspark.sql.functions import dayofweek

df = df.withColumn("weekday", dayofweek(df["date"]))

# -------------------------------
# -------------------------------
# 4. Feature Engineering
# -------------------------------

from pyspark.sql.functions import to_date, month, dayofweek, quarter
from pyspark.sql.window import Window
from pyspark.sql.functions import lag

# Convert date
windowSpec = Window.partitionBy("month").orderBy("date")

# Time-based features
df = df.withColumn("month", month(df["date"]))
df = df.withColumn("weekday", dayofweek(df["date"]))
df = df.withColumn("quarter", quarter(df["date"]))

# Lag feature (previous day)
windowSpec = Window.orderBy("date")
df = df.withColumn("prev_day", lag("transaction_volume", 1).over(windowSpec))

# Remove null (first row)
df = df.dropna()
# -------------------------------
# 5. Remove Outliers
# -------------------------------
df = df.filter((col("transaction_volume") > 0) & (col("transaction_volume") < 10000))

# -------------------------------
# 6. Prepare Features
# -------------------------------
assembler = VectorAssembler(
    inputCols=["month", "weekday", "quarter", "prev_day"],
    outputCol="features"
)

# ✅ KEEP date column
df = assembler.transform(df).select(
    "date", "features", "transaction_volume"
)
# -------------------------------
# 7. Train-Test Split
# -------------------------------
train_data, test_data = df.randomSplit([0.8, 0.2], seed =42)

# -------------------------------
# 8. Train Model
# -------------------------------
lr = LinearRegression(
    featuresCol="features",
    labelCol="transaction_volume"
)

model = lr.fit(train_data)

# -------------------------------
# 9. Make Predictions
# -------------------------------
predictions = model.transform(test_data).select(
    "date", "transaction_volume", "prediction"
)
print("Predictions:")
predictions.show(5)

# -------------------------------
# 10. Evaluate Model
# -------------------------------
evaluator_rmse = RegressionEvaluator(
    labelCol="transaction_volume",
    predictionCol="prediction",
    metricName="rmse"
)

evaluator_r2 = RegressionEvaluator(
    labelCol="transaction_volume",
    predictionCol="prediction",
    metricName="r2"
)

rmse = evaluator_rmse.evaluate(predictions)
r2 = evaluator_r2.evaluate(predictions)

print("RMSE:", rmse)
print("R2:", r2)

# -------------------------------
# -------------------------------
# 11. Visualization
# -------------------------------
pdf = predictions.select("date", "transaction_volume", "prediction").toPandas()
pdf = pdf.sort_values("date")

# Residual/Error Calculation
pdf["error"] = pdf["transaction_volume"] - pdf["prediction"]

# Plot 1: Scatter Plot
plt.figure()
plt.scatter(pdf["transaction_volume"], pdf["prediction"])

# Perfect Prediction Reference Line
plt.plot(
    [pdf["transaction_volume"].min(), pdf["transaction_volume"].max()],
    [pdf["transaction_volume"].min(), pdf["transaction_volume"].max()],
    'r--'
)

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.grid(True)

# Plot 2: Residual Plot
plt.figure()
plt.scatter(pdf["prediction"], pdf["error"])
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted")
plt.ylabel("Error")
plt.title("Residual Plot")
plt.grid(True)

# Plot 3: Line Plot
plt.figure(figsize=(10,5))
plt.plot(pdf["date"], pdf["transaction_volume"], label="Actual")
plt.plot(pdf["date"], pdf["prediction"], label="Predicted")
plt.xticks(rotation=45)
plt.title("Transaction Volume Forecast")
plt.xlabel("Date")
plt.ylabel("Transaction Volume")
plt.legend()
plt.tight_layout()

# Show all graphs together
plt.show()
# -------------------------------
# 12. Stop Spark
# -------------------------------
spark.stop()