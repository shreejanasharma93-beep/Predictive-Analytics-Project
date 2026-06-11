import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# --- App Configuration ---
st.set_page_config(page_title="Sales Predictive Analytics", layout="wide")

st.title("📈 Predictive Analytics: Sales Forecasting")
st.markdown("""
This dashboard demonstrates a complete predictive modeling workflow. 
It uses historical sales data to train a **Linear Regression** model and forecast future trends.
""")

# --- 1. Load Data ---
st.header("1. Historical Sales Data")
st.write("Loading raw data from `historical_sales.csv`...")

@st.cache_data
def load_data():
    try:
        return pd.read_csv("historical_sales.csv")
    except FileNotFoundError:
        st.error("Data file not found. Please run `generate_data.py` first.")
        return pd.DataFrame()

raw_df = load_data()

if raw_df.empty:
    st.stop()

with st.expander("View Raw Data (Includes intentional dirty data)"):
    st.dataframe(raw_df)

# --- 2. Clean and Preprocess ---
st.header("2. Data Cleaning & Preprocessing")
st.markdown("""
Real-world data is messy! We need to clean it before training the model:
1. Convert all `Month` and `Sales` columns strictly to numbers.
2. Drop rows where conversion fails (yielding `NaN`).
""")

# Convert to numeric, forcing errors to NaN
cleaned_df = raw_df.copy()
cleaned_df['Month'] = pd.to_numeric(cleaned_df['Month'], errors='coerce')
cleaned_df['Sales'] = pd.to_numeric(cleaned_df['Sales'], errors='coerce')

# Drop missing values
cleaned_df.dropna(inplace=True)

with st.expander("View Cleaned Data"):
    st.dataframe(cleaned_df)
    st.success(f"Removed {len(raw_df) - len(cleaned_df)} dirty rows.")

# --- 3. Model Training ---
st.header("3. Train the Linear Regression Model")

# Prepare X and y
X = cleaned_df[['Month']]
y = cleaned_df['Sales']

# Split into Training (80%) and Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

st.write(f"Training set: **{len(X_train)}** months | Testing set: **{len(X_test)}** months")

# Fit the model
model = LinearRegression()
model.fit(X_train, y_train)

st.success("✅ Model Trained Successfully!")

# --- 4. Evaluate Model Accuracy ---
st.header("4. Model Evaluation")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

col1, col2 = st.columns(2)
col1.metric("Mean Absolute Error (MAE)", f"${mae:,.2f}")
col2.metric("R² Score", f"{r2:.4f}")

st.markdown("""
* **MAE** tells us the average dollar amount our predictions are off by.
* **R² Score** (closer to 1.0 is better) tells us how much of the variance in sales is explained by the trend.
""")

# --- 5. Forecast and Visualize ---
st.header("5. Predict Future Trends & Visualize")

# Ask user how many months into the future to predict
forecast_months = st.slider("Select how many future months to forecast:", min_value=1, max_value=24, value=6)

# Generate future months
last_month = int(cleaned_df['Month'].max())
future_months = np.arange(last_month + 1, last_month + 1 + forecast_months)
X_future = pd.DataFrame({'Month': future_months})

# Predict future sales
future_predictions = model.predict(X_future)

# --- Plotting ---
fig, ax = plt.subplots(figsize=(10, 5))

# Plot historical actuals
ax.scatter(cleaned_df['Month'], cleaned_df['Sales'], color='blue', label='Actual Sales (Historical)', alpha=0.6)

# Plot historical regression line
X_all_historical = pd.DataFrame({'Month': np.arange(1, last_month + 1)})
ax.plot(X_all_historical, model.predict(X_all_historical), color='green', linestyle='-', label='Fitted Trend')

# Plot future predictions
ax.plot(future_months, future_predictions, color='red', linestyle='--', label='Future Forecast')
ax.scatter(future_months, future_predictions, color='red', alpha=0.8)

ax.set_title("Sales Forecast: Historical Trend & Future Projections")
ax.set_xlabel("Month")
ax.set_ylabel("Sales ($)")
ax.legend()
ax.grid(True, linestyle=':', alpha=0.7)

st.pyplot(fig)

st.write("### Predicted Future Data Table")
future_df = pd.DataFrame({
    'Future Month': future_months,
    'Predicted Sales': np.round(future_predictions, 2)
})
st.dataframe(future_df.set_index('Future Month').T)
