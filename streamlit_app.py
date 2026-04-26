import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Housing Price Predictor", layout="wide")

st.title("🏠 Boston Housing Price Prediction Dashboard")

@st.cache_data
def load_data():
    try:
        data = pd.read_csv("Boston_Housing.csv")
        data.dropna(inplace=True)
        return data
    except:
        from sklearn.datasets import fetch_california_housing
        data = fetch_california_housing(as_frame=True)
        return data.frame

dataset = load_data()

st.success("Dataset Loaded Successfully ✅")

st.write("### Dataset Preview")
st.dataframe(dataset.head())

st.write("### Correlation Heatmap")

fig, ax = plt.subplots()
corr = dataset.corr(numeric_only=True)
sns.heatmap(corr, cmap='coolwarm', ax=ax)
st.pyplot(fig)

x = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(x_train, y_train)

from sklearn.metrics import r2_score
y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)

st.write(f"### 📊 R² Score: {r2:.4f}")

st.write("### 🔮 Predict House Price")

input_data = []
for col in x.columns:
    val = st.number_input(f"{col}", value=float(x[col].mean()))
    input_data.append(val)

if st.button("Predict"):
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)
    st.success(f"💰 Predicted Price: {prediction[0]:.2f}")
