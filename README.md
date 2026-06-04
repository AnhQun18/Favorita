# Store Sales Forecasting - Corporación Favorita

## 1. Project Overview
This project focuses on building a robust multivariate time-series forecasting model to predict daily retail sales for Corporación Favorita, a major supermarket chain in Ecuador. The dataset (2013-2017) spans 54 stores and 33 product families, presenting unique challenges such as high seasonality, macroeconomic impacts (oil prices), overlapping holiday events, and a significant proportion of zero-sales days.

## 2. Advanced Data Preprocessing & Feature Engineering
To ensure model integrity and prevent data leakage, a strict 80/20 train/validation split was applied prior to any data transformation. Key engineering steps include:
*   **Complex Event Handling:** Accurately processed holidays based on their scope (Local, Regional, National) and handled edge cases where multiple events occurred on the same day.
*   **Time-Series Features:** Extracted targeted lag features (7-day, 30-day, and quarterly) to capture cyclic purchasing behaviors[cite: 4].
*   **Spatial Clustering:** Clustered cities into "sales hotspots" to capture geographic purchasing trends[cite: 4].
*   **Target Transformation:** Applied `log1p` transformation to the sales target to stabilize variance and improve regression performance[cite: 4].

## 3. The Two-Step Machine Learning Architecture
To resolve the prevalent "zero-sales" issue in retail data, a specialized Two-Step Modeling pipeline was implemented[cite: 4]:
1.  **Step 1 - Classification (XGBoost Classifier):** Predicts whether a specific product family in a store will have any sales on a given day (`has_sales` = 1 or 0)[cite: 4].
2.  **Step 2 - Regression (LightGBM/XGBoost Regressor):** Forecasts the actual sales volume exclusively for instances predicted as `has_sales` = 1[cite: 4]. 

*Final Predictions:* If Step 1 predicts 0, sales are set to 0. Otherwise, the Step 2 regression output is inversely transformed and applied[cite: 4].

## 4. Model Performance & Evaluation
The Two-Step LightGBM architecture significantly outperformed the Linear Regression baseline, eliminating negative predictions and demonstrating excellent generalization with no signs of overfitting/underfitting[cite: 4]:
*   **Classification Metrics:** Accuracy: 0.9348 | Precision: 0.9690 | F1-Score: 0.9610 | ROC AUC: 0.9705[cite: 4].
*   **Regression Metrics:** R2 Score: 0.93[cite: 4].
*   **Overall Pipeline Error:** RMSLE: 0.4822 | RMSE: 362.57 | MAE: 90.00[cite: 4].

## 5. Key Differentiators
*   **Zero Data Leakage:** Disciplined train/validation splitting methodology[cite: 4].
*   **Non-linear Mastery:** Successfully captured complex seasonality and macroeconomic factors without generating negative sales predictions[cite: 4].
*   **Algorithmic Synergy:** The two-step approach vastly reduced prediction errors caused by zero-value days compared to traditional single-step models[cite: 4].

## 6. Technologies Used
*   **Language:** Python[cite: 4].
*   **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn[cite: 4].
*   **Models:** XGBoost, LightGBM, Linear Regression[cite: 4].
