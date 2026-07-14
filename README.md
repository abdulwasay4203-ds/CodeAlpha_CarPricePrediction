# CodeAlpha_CarPricePrediction

## CodeAlpha Data Science Internship — Task 3

### 📌 Objective
Build a machine learning regression model to predict the selling price of used cars based on features like present price, driven kilometers, fuel type, transmission, and car age.

### 📊 Dataset
`car data.csv` — 301 records with 9 features covering used car listings.

**Features:**
- `Car_Name` — name/model of the car
- `Year` — manufacturing year (converted to Car_Age)
- `Selling_Price` — target variable (in Lakhs)
- `Present_Price` — current showroom price (in Lakhs)
- `Driven_kms` — total kilometers driven
- `Fuel_Type` — Petrol / Diesel / CNG
- `Selling_type` — Dealer / Individual
- `Transmission` — Manual / Automatic
- `Owner` — number of previous owners

### 🔧 Workflow
1. **Data Loading & Exploration** — checked shape, data types, missing values, summary statistics
2. **Feature Engineering** — created `Car_Age` from `Year` (2024 - Year), dropped `Car_Name` and `Year`
3. **Encoding** — Label Encoding for categorical columns (Fuel_Type, Selling_type, Transmission)
4. **EDA** — price distribution, correlation heatmap, scatter plots (Present Price vs Selling Price, KMs vs Price), boxplot by Fuel Type
5. **Model Training** — compared 4 regression models:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
6. **Evaluation** — MAE, RMSE, R2 Score for each model
7. **Feature Importance** — identified which features most influence car prices

### ✅ Results
| Model | R2 Score | MAE | RMSE |
|---|---|---|---|
| **Gradient Boosting** | **0.9656** | **0.5556** | **0.8907** |
| Random Forest | 0.9593 | 0.6389 | 0.9686 |
| Decision Tree | 0.9106 | 0.8484 | 1.4353 |
| Linear Regression | 0.8467 | 1.2219 | 1.8792 |

Gradient Boosting achieved the best R2 score of **96.56%**, meaning the model explains 96.56% of the variance in car selling prices.

**Top Feature:** `Present_Price` (88.4% importance) — the current showroom price is the strongest predictor of a car's resale value.

### 📁 Files
- `car_price_prediction.py` — main script
- `car data.csv` — dataset
- `price_distribution.png` — distribution of car selling prices
- `correlation_heatmap.png` — feature correlation heatmap
- `feature_vs_price.png` — scatter plots (Present Price & KMs vs Selling Price)
- `price_by_fuel_type.png` — price distribution by fuel type
- `model_comparison.png` — R2 score comparison across models
- `actual_vs_predicted.png` — actual vs predicted prices for best model
- `feature_importance.png` — feature importance chart

### ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python car_price_prediction.py
```

### 🛠 Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

---
*Submitted as part of the CodeAlpha Data Science Internship.*
