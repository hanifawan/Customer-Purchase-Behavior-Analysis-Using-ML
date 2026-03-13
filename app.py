# app.py - Optimized Version
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Customer Purchase Behavior Analysis", layout="wide")

# --- Load Dataset ---
@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

df = load_data()

# --- Title ---
st.title("Customer Purchase Behavior Analysis Using ML")

# --- Dataset Preview ---
st.subheader("Dataset Preview")
st.dataframe(df.head())

# --- Data Info ---
st.write("Dataset Shape:", df.shape)
st.write("Columns:", df.columns.tolist())
st.write("Missing Values:")
st.write(df.isnull().sum())

# --- Encode Categorical ---
le = LabelEncoder()
df['Genre'] = le.fit_transform(df['Genre'])
st.write("Categorical 'Genre' encoded.")

# --- Normalize Numerical Features ---
scaler = StandardScaler()
df[['Age','Annual Income (k$)','Spending Score (1-100)']] = scaler.fit_transform(
    df[['Age','Annual Income (k$)','Spending Score (1-100)']]
)
st.write("Numerical features normalized.")

# --- EDA ---
st.subheader("Exploratory Data Analysis")
st.write("### Gender Distribution")
gender_counts = df['Genre'].value_counts()
st.bar_chart(gender_counts)

st.write("### Age Distribution")
fig1, ax1 = plt.subplots(figsize=(5,3))
ax1.hist(df['Age'], bins=10, color='skyblue', edgecolor='black')
ax1.set_xlabel("Age")
ax1.set_ylabel("Count")
st.pyplot(fig1)

st.write("### Income vs Spending Score")
fig2, ax2 = plt.subplots(figsize=(5,3))
ax2.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], color='orange')
ax2.set_xlabel("Annual Income (k$)")
ax2.set_ylabel("Spending Score (1-100)")
st.pyplot(fig2)

# --- ML Models ---
st.subheader("Machine Learning Models")

X = df[['Genre','Age','Annual Income (k$)']]
y = (df['Spending Score (1-100)'] > df['Spending Score (1-100)'].mean()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

log_model = LogisticRegression()
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_test)

# --- Evaluation ---
st.subheader("Model Evaluation")

st.write("### Logistic Regression")
st.write("Accuracy:", accuracy_score(y_test, log_pred))
st.write("Precision:", precision_score(y_test, log_pred))
st.write("Recall:", recall_score(y_test, log_pred))
st.write("F1 Score:", f1_score(y_test, log_pred))

st.write("### Decision Tree")
st.write("Accuracy:", accuracy_score(y_test, tree_pred))
st.write("Precision:", precision_score(y_test, tree_pred))
st.write("Recall:", recall_score(y_test, tree_pred))
st.write("F1 Score:", f1_score(y_test, tree_pred))

st.subheader("Conclusion")
st.write("""
This app analyzes customer spending behavior using Logistic Regression and Decision Tree. 
Patterns can help businesses identify high-value customers.
""")