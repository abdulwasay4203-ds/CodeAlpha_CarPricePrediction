import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150

df = pd.read_csv("car data.csv")

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)
print("\nSummary statistics:\n", df.describe())

df["Car_Age"] = 2024 - df["Year"]
df = df.drop(columns=["Car_Name", "Year"])

le = LabelEncoder()
for col in ["Fuel_Type", "Selling_type", "Transmission"]:
    df[col] = le.fit_transform(df[col])

print("\nProcessed dataset (first 5 rows):")
print(df.head())

plt.figure(figsize=(8, 5))
sns.histplot(df["Selling_Price"], bins=30, kde=True, color="steelblue")
plt.title("Distribution of Car Selling Price")
plt.xlabel("Selling Price (in Lakhs)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("price_distribution.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=df, x="Present_Price", y="Selling_Price", ax=axes[0], color="steelblue", alpha=0.6)
axes[0].set_title("Present Price vs Selling Price")
axes[0].set_xlabel("Present Price (Lakhs)")
axes[0].set_ylabel("Selling Price (Lakhs)")

sns.scatterplot(data=df, x="Driven_kms", y="Selling_Price", ax=axes[1], color="coral", alpha=0.6)
axes[1].set_title("Driven KMs vs Selling Price")
axes[1].set_xlabel("Driven KMs")
axes[1].set_ylabel("Selling Price (Lakhs)")

plt.tight_layout()
plt.savefig("feature_vs_price.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Fuel_Type", y="Selling_Price")
plt.title("Selling Price by Fuel Type (0=CNG, 1=Diesel, 2=Petrol)")
plt.xlabel("Fuel Type")
plt.ylabel("Selling Price (Lakhs)")
plt.tight_layout()
plt.savefig("price_by_fuel_type.png")
plt.close()

print("\nEDA plots saved.")

X = df.drop(columns=["Selling_Price"])
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"\n{'='*50}\nModel: {name}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

results_df = pd.DataFrame(results).T.sort_values("R2", ascending=False)
print("\nModel Comparison:\n", results_df)

plt.figure(figsize=(9, 5))
results_df["R2"].plot(kind="bar", color="steelblue")
plt.title("Model Comparison - R2 Score")
plt.ylabel("R2 Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()

best_model_name = results_df.index[0]
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_best, alpha=0.6, color="steelblue")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=2)
plt.title(f"Actual vs Predicted Price - {best_model_name}")
plt.xlabel("Actual Price (Lakhs)")
plt.ylabel("Predicted Price (Lakhs)")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

if hasattr(best_model, "feature_importances_"):
    feat_imp = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    feat_imp.plot(kind="bar", color="coral")
    plt.title(f"Feature Importances - {best_model_name}")
    plt.ylabel("Importance")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()
    print("\nFeature Importances:\n", feat_imp)

print(f"\nBest model: {best_model_name}")
print(f"R2 Score: {results[best_model_name]['R2']:.4f}")
print(f"MAE:      {results[best_model_name]['MAE']:.4f}")
print(f"RMSE:     {results[best_model_name]['RMSE']:.4f}")
print("\nDone! All plots saved in the current directory.")
