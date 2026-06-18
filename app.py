import streamlit as st
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt

# Title
st.title("Credit Risk Data Analysis Dashboard")

# Load Dataset
dp = pd.read_csv("credit_record.csv")
dt = pd.read_csv("application_record.csv")

# Merge Data
df = pd.merge(dp, dt, on="ID")

# Data Cleaning
df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")
df["DAYS_BIRTH"] = abs(df["DAYS_BIRTH"]) // 365
df["DAYS_EMPLOYED"] = abs(df["DAYS_EMPLOYED"]) // 365


# Show Dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())


# 1. Credit Risk Distribution
st.subheader("1. Credit Risk Distribution")
fig, ax = plt.subplots()
sb.countplot(x="CREDIT_RISK", data=df, ax=ax)
ax.set_title("Distribution of Credit Risk")
st.pyplot(fig)

st.write(
    "Shows the number of Good (0) and Bad (1) credit customers."
)


# 2. STATUS Distribution
st.subheader("2. STATUS Category Distribution")
fig, ax = plt.subplots()
sb.countplot(x="STATUS", data=df, ax=ax)
ax.set_title("STATUS Category")
st.pyplot(fig)

st.write(df["STATUS"].value_counts())


# 3. Annual Income Distribution
st.subheader("3. Annual Income Distribution")
fig, ax = plt.subplots(figsize=(10,4))
sb.histplot(df["AMT_INCOME_TOTAL"], bins=20, ax=ax)
ax.set_title("Distribution of Annual Income")
st.pyplot(fig)

st.info(
    "Most customers have lower to middle income levels, with few high-income outliers. The distribution is positively skewed."
)


# 4. Customer Age Distribution
st.subheader("4. Customer Age Distribution")
fig, ax = plt.subplots(figsize=(10,4))
sb.histplot(df["DAYS_BIRTH"], bins=20, ax=ax)
ax.set_title("Customer Age Distribution")
st.pyplot(fig)

st.write("Most customers are between 30 and 60 years old.")


# 5. Employment Length Distribution
st.subheader("5. Employment Length Distribution")
fig, ax = plt.subplots(figsize=(10,4))
sb.histplot(df["DAYS_EMPLOYED"], bins=10, ax=ax)
ax.set_title("Employment Length Distribution")
st.pyplot(fig)


# 6. Family Member Count
st.subheader("6. Family Member Count")
fig, ax = plt.subplots()
sb.countplot(x="CNT_FAM_MEMBERS", data=df, ax=ax)
ax.set_title("Family Member Count")
st.pyplot(fig)

st.write(df["CNT_FAM_MEMBERS"].value_counts())


# 7. Annual Income vs Credit Risk
st.subheader("7. Annual Income by Credit Risk")
fig, ax = plt.subplots()
sb.boxplot(
    x="CREDIT_RISK",
    y="AMT_INCOME_TOTAL",
    data=df,
    ax=ax
)
ax.set_title("Annual Income by Credit Risk")
st.pyplot(fig)

st.write(
    "Good and bad credit customers have similar income ranges, but good customers have more high-income outliers."
)


# 8. Occupation Type vs Credit Risk
st.subheader("8. Occupation Type and Credit Risk")

fig, ax = plt.subplots(figsize=(12,5))
sb.barplot(
    x="OCCUPATION_TYPE",
    y="CREDIT_RISK",
    data=df,
    ax=ax
)

plt.xticks(rotation=90)
ax.set_title("Occupation Type vs Credit Risk")
st.pyplot(fig)


# 9. Correlation Heatmap
st.subheader("9. Correlation Between Numerical Features")

corr = df.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(10,6))
sb.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)


# 10. Annual Income Outliers
st.subheader("10. Annual Income Outliers")

fig, ax = plt.subplots()
sb.boxplot(
    x=df["AMT_INCOME_TOTAL"],
    ax=ax
)

ax.set_title("Annual Income Outliers")
st.pyplot(fig)


# 11. Income Type vs Credit Risk
st.subheader("11. Credit Risk by Income Type")

fig, ax = plt.subplots(figsize=(10,4))
sb.barplot(
    x="NAME_INCOME_TYPE",
    y="CREDIT_RISK",
    data=df,
    ax=ax
)

plt.xticks(rotation=45)

ax.set_title("Credit Risk by Income Type")

st.pyplot(fig)

st.success("Credit Risk Analysis Completed Successfully")
