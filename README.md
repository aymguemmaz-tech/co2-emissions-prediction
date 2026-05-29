# Vehicle CO2 Emissions Prediction

A machine learning regression project that predicts a vehicle's CO2 emissions (g/km) from its engine and fuel features.

## Overview

- **Problem:** Regression — predict continuous CO2 emissions.
- **Data:** 1,067 vehicles with engine size, cylinders, fuel consumption, vehicle class, and fuel type.
- **Models compared:** Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting.

## Results

| Model | R² (test) | MAE | RMSE |
|---|---|---|---|
| Gradient Boosting | 0.997 | 2.29 | 3.31 |
| Decision Tree | 0.997 | 1.23 | 3.34 |
| Random Forest | 0.994 | 1.37 | 5.08 |
| Ridge Regression | 0.992 | 3.53 | 5.66 |
| Linear Regression | 0.992 | 3.37 | 5.73 |

All models reach high accuracy because fuel consumption is a strong physical predictor of CO2.

## Pipeline

1. Data loading and cleaning
2. Exploratory Data Analysis (EDA)
3. Feature scaling + one-hot encoding (scikit-learn `Pipeline` + `ColumnTransformer`)
4. Train and compare 5 models with 5-fold cross-validation
5. Evaluate the best model

## Files

- `CO2_Emissions_ML_Project.ipynb` — full notebook with EDA, models, and plots
- `co2_pipeline.py` — clean script version of the pipeline
- `FuelConsumptionCo2.csv` — dataset

## How to run

```bash
pip install -r requirements.txt
python co2_pipeline.py
# or open the notebook:
jupyter notebook CO2_Emissions_ML_Project.ipynb
```

## Tech

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn
