# Bakery Sales Revenue Forecasting

## Problem Statement
A bakery chain requires a daily revenue forecasting model to optimize perishable goods inventory and improve cash flow planning. Accurate demand predictions help reduce food waste and prevent stockouts during peak periods.

## Data
- **Source:** Kaggle (Historical Bakery Sales Dataset).
- **Volume:** ~19,300 transaction records spanning two years (2023-2024).
- **Features:** Product details, discounts, customer segments, holiday indicators, and weather conditions.

## Methodology
1. **Data Preprocessing:** Handled missing values in `Festival` and `Promotion_Type` columns. Converted string dates to datetime objects.
2. **Exploratory Data Analysis (EDA):** 
   - Identified strong seasonality with revenue peaks in September and December.
   - Discovered that weekday average check size is stable, meaning revenue spikes are driven by transaction volume rather than larger basket sizes.
3. **Feature Engineering:** 
   - Aggregated raw transaction data into a daily time series.
   - Generated temporal features: `Lag_1` (yesterday's revenue), `Lag_7` (revenue one week ago), and `Rolling_Mean_7` (7-day moving average). All lag features were shifted to prevent data leakage.
   - Merged external context: binary holiday flag (`Is_Festival`) and average daily temperature (`Avg_Temp`).
4. **Modeling:** 
   - Algorithm: `RandomForestRegressor` (150 estimators).
   - Validation: Chronological split (80% train, 20% test) with `shuffle=False` to strictly respect the time dimension.

## Results
| Model Iteration | Features | MAE | RMSE |
| :--- | :--- | :--- | :--- |
| V1 (Baseline) | Temporal features only | $1,653.54 | $2,314.55 |
| **V2 (Enhanced)** | **+ Holiday & Weather context** | **$1,133.84** | **$1,540.41** |

Adding business context (holidays and weather) reduced the Mean Absolute Error (MAE) by **31%**. Feature importance analysis revealed that `Is_Festival` is the strongest predictor (45% importance), followed by recent revenue trends (`Lag_1`, 10%).

![Actual vs Forecast](reports/figures/forecast_plot.png)

## Setup & Execution
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter