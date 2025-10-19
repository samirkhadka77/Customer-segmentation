# 🛍️ Customer Segmentation Using K-Means Clustering  

## 📌 Overview  
This project performs **customer segmentation analysis** using data from a marketing dataset (`customer_segmentation.csv`).  
The main goal is to identify distinct customer groups based on their **demographics, spending behavior, and purchase habits** using **K-Means Clustering**.  

Such segmentation helps businesses in:
- Personalized marketing campaigns 🎯  
- Improving customer retention 💬  
- Enhancing product recommendation systems 🛒  

---

## 📊 Project Workflow  

### **1. Data Loading & Cleaning**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('customer_segmentation.csv')
df.dropna(inplace=True)
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
df["Age"] = 2025 - df["Year_Birth"]
df["Total_children"] = df["Kidhome"] + df["Teenhome"]

spend_cols = ["MntWines", "MntFruits", "MntMeatProducts", 
              "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
df["Total_spending"] = df[spend_cols].sum(axis=1)
df["Customer_Since"] = (pd.Timestamp("today") - df["Dt_Customer"]).dt.days


sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

sns.histplot(df["Total_spending"], bins=30, kde=True)
plt.title("Total Spending Distribution")
plt.show()

sns.boxplot(x="Education", y="Income", data=df)
plt.xticks(rotation=45)
plt.title("Income by Education Level")
plt.show()

sns.boxplot(x="Marital_Status", y="Total_spending", data=df)
plt.title("Total Spending by Marital Status")
plt.xticks(rotation=45)
plt.show()

corr = df[["Income","Age","Recency","Total_spending",
            "NumWebPurchases","NumStorePurchases"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()


pivot_income = df.pivot_table(index="Education", 
                              values="Income", 
                              columns="Marital_Status", 
                              aggfunc="mean")
sns.heatmap(pivot_income, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title("Average Income by Education and Marital Status")
plt.show()


df["AcceptedAny"] = df[["AcceptedCmp1", "AcceptedCmp2", 
                        "AcceptedCmp3", "AcceptedCmp4", 
                        "AcceptedCmp5", "Response"]].sum(axis=1)
df["AcceptedAny"] = df["AcceptedAny"].apply(lambda x: 1 if x > 0 else 0)

group2 = df.groupby("Marital_Status")["AcceptedAny"].mean().sort_values(ascending=False)
group2.plot(kind="bar", color="lightgreen")
plt.title("Campaign Acceptance Rate by Marital Status")
plt.ylabel("Acceptance Rate")
plt.xticks(rotation=45)
plt.show()


bins = [18, 30, 40, 50, 60, 70, 90]
labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"]
df["Agegroup"] = pd.cut(df["Age"], bins=bins, labels=labels)

group3 = df.groupby("Agegroup")["Income"].mean()
group3.plot(kind="barh", color="orange")
plt.title("Average Income by Age Group")
plt.xlabel("Average Income")
plt.show()


from sklearn.preprocessing import StandardScaler

features = ["Age", "Income", "Total_spending", "NumWebPurchases", 
            "NumStorePurchases", "NumWebVisitsMonth", "Recency"]
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


from sklearn.cluster import KMeans

wcss = []
for i in range(2, 10):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(2,10), wcss, marker='o')
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS")
plt.show()


from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_scaled)
df["PCA1"], df["PCA2"] = pca_data[:,0], pca_data[:,1]

sns.scatterplot(x="PCA1", y="PCA2", hue="Cluster", data=df, palette="Set1")
plt.title("Customer Segments Visualization using PCA")
plt.show()
