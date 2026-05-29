"""
CO2 Emissions Prediction - Full ML Pipeline
MSc Final Project
Predict vehicle CO2 emissions (g/km) from engine and fuel features.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
sns.set_style("whitegrid")

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv("/mnt/user-data/uploads/FuelConsumptionCo2.csv")
print("Data loaded:", df.shape)

# Drop constant column (MODELYEAR is the same for all rows)
df = df.drop(columns=["MODELYEAR"])

# ----------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ----------------------------------------------------------------------
target = "CO2EMISSIONS"
num_features = ["ENGINESIZE", "CYLINDERS", "FUELCONSUMPTION_CITY",
                "FUELCONSUMPTION_HWY", "FUELCONSUMPTION_COMB",
                "FUELCONSUMPTION_COMB_MPG"]
cat_features = ["VEHICLECLASS", "FUELTYPE"]

# Plot 1: target distribution
plt.figure(figsize=(8, 4))
sns.histplot(df[target], kde=True, color="#2E5BBA")
plt.title("Distribution of CO2 Emissions (g/km)")
plt.xlabel("CO2 Emissions")
plt.tight_layout()
plt.savefig("plot_target_dist.png", dpi=120)
plt.close()

# Plot 2: correlation heatmap (numeric)
plt.figure(figsize=(8, 6))
corr = df[num_features + [target]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plot_correlation.png", dpi=120)
plt.close()

# Plot 3: engine size vs CO2 by fuel type
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="ENGINESIZE", y=target, hue="FUELTYPE", alpha=0.6)
plt.title("Engine Size vs CO2 Emissions by Fuel Type")
plt.tight_layout()
plt.savefig("plot_engine_vs_co2.png", dpi=120)
plt.close()

print("EDA plots saved.")

# ----------------------------------------------------------------------
# 3. PREPARE FEATURES
# ----------------------------------------------------------------------
X = df[num_features + cat_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# Preprocessing: scale numeric, one-hot encode categorical
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
])

# ----------------------------------------------------------------------
# 4. TRAIN & COMPARE MODELS
# ----------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
}

results = []
fitted = {}

for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()

    results.append({"Model": name, "MAE": mae, "RMSE": rmse,
                    "R2 (test)": r2, "R2 (CV)": cv})
    fitted[name] = pipe

results_df = pd.DataFrame(results).sort_values("R2 (test)", ascending=False)
print("\nModel comparison:")
print(results_df.round(3).to_string(index=False))

results_df.round(4).to_csv("model_results.csv", index=False)

# ----------------------------------------------------------------------
# 5. BEST MODEL: predicted vs actual
# ----------------------------------------------------------------------
best_name = results_df.iloc[0]["Model"]
best_pipe = fitted[best_name]
best_pred = best_pipe.predict(X_test)

plt.figure(figsize=(6, 6))
plt.scatter(y_test, best_pred, alpha=0.5, color="#2E5BBA")
lims = [y_test.min(), y_test.max()]
plt.plot(lims, lims, "r--", linewidth=1.5)
plt.xlabel("Actual CO2")
plt.ylabel("Predicted CO2")
plt.title(f"Predicted vs Actual — {best_name}")
plt.tight_layout()
plt.savefig("plot_pred_vs_actual.png", dpi=120)
plt.close()

# Plot: model comparison bar
plt.figure(figsize=(8, 4))
sns.barplot(data=results_df, x="R2 (test)", y="Model", palette="viridis")
plt.title("Model Comparison (Test R2)")
plt.xlim(0.9, 1.0)
plt.tight_layout()
plt.savefig("plot_model_compare.png", dpi=120)
plt.close()

print(f"\nBest model: {best_name}")
print("All outputs saved.")
