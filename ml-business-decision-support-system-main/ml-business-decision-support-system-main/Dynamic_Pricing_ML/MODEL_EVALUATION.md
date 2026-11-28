# Model Accuracy & Testing Report

## Overview
This document explains the model's performance metrics, how to interpret them, and what they mean for your Dynamic Pricing application.

---

## Key Metrics Explained

### 1. **R² Score (Coefficient of Determination): 0.0007**
- **What it means:** Only 0.07% of the variance in `units_sold` is explained by the model's features.
- **Interpretation:** The model has **very weak predictive power**.
- **Scale:** 
  - 1.0 = Perfect prediction
  - 0.5 = Model explains 50% of variance (acceptable)
  - 0.0 = Model performs no better than predicting the average
  - <0 = Model worse than just guessing the mean

**Why is it so low?**
- The synthetic features we added (`competitor_price`, `inventory_level`, `is_promotion`, `is_holiday`) don't strongly correlate with actual sales in the UCI dataset.
- Real retail demand depends on many unmeasured factors: product category, customer behavior, seasonality, stock-outs, etc.

---

### 2. **MAE (Mean Absolute Error): 11.48 units**
- **What it means:** On average, predictions are off by about 11 units.
- **Interpretation:** If actual sales are 50 units, the model might predict 38-62 units.
- **Is this good?** Depends on your average order size:
  - If avg order = 5 units → 11.48 error is significant (230% error)
  - If avg order = 100 units → 11.48 error is acceptable (11.5% error)

**From the data:** Average actual sales = 12.03 units, so average error (11.48) is nearly equal to the mean value.

---

### 3. **RMSE (Root Mean Squared Error): 101.71**
- **What it means:** RMSE penalizes large errors more than small ones.
- **Why it's larger than MAE:** Some predictions have **huge errors** (up to 12,660 units wrong!).
- **Interpretation:** The model makes occasional catastrophic mistakes.

---

### 4. **MAPE (Mean Absolute % Error): 179.58%**
- **What it means:** On average, predictions are off by ~180%.
- **Interpretation:** This is terrible for forecasting. (Good MAPE is <5%)
- **Why so high?** Many actual sales are 1-5 units, so even small absolute errors become large percentage errors.

---

### 5. **Median Absolute Error: 4.63 units**
- **What it means:** 50% of predictions have error ≤ 4.63 units.
- **The good news:** Half the predictions are reasonably close.
- **The catch:** The other 50% have much larger errors.

---

## How the Model Actually Performs

### Prediction Accuracy by Tolerance
From the test results:
- ✅ **56.52%** of predictions are within ±5 units (good)
- ✅ **79.99%** of predictions are within ±10 units (acceptable)
- ✅ **92.51%** of predictions are within ±20 units (OK for rough estimates)
- ✅ **97.24%** of predictions are within ±50 units (very loose)

**Interpretation:** If you just need rough ballpark estimates, the model is somewhat useful. For precise pricing decisions, it's not reliable.

---

## Why Is the Model Performance So Poor?

### 1. **Poor Feature Engineering**
   - We added random synthetic features instead of deriving them from actual data.
   - `competitor_price` = random variation of `our_price` (not real competitors!)
   - `inventory_level` = random 100-1000 (not correlated with sales)
   - `is_promotion` = random 20% (not based on actual promotions)

### 2. **Mismatched Data**
   - UCI Online Retail II is transactional data (each row = one customer transaction)
   - The original synthetic data was daily aggregate sales
   - Our features (day_of_week, inventory) don't match the data granularity

### 3. **Missing Critical Features**
   - Product category (electronics vs apparel affects demand differently)
   - Customer segment (wholesale vs retail)
   - Marketing campaigns
   - Seasonal trends
   - Product lifecycle stage

---

## How to Test the Model Yourself

### Run the Testing Script
```bash
python 3_test_model.py
```

**What it shows:**
- Overall evaluation metrics (R², RMSE, MAE, etc.)
- Sample predictions vs actual values
- Error distribution
- Model accuracy by tolerance levels
- Scenario testing (how model responds to different conditions)

### Test on Specific Scenarios
The script tests two scenarios:

**Scenario 1:** Regular Monday, no holiday, no promo
- Our Price: $10, Competitor: $10, Inventory: 500
- **Prediction: 5 units**

**Scenario 2:** Saturday during holiday with promotion
- Our Price: $8 (lower), Competitor: $10, Inventory: 800
- **Prediction: 5 units** (same!)

**Observation:** The model doesn't respond strongly to price changes or promotions—another sign of poor feature correlation.

---

## Interpreting Results: Is the Model Working Right?

### ❌ What's NOT Working:
1. **Low R² (0.0007):** Features barely predict demand.
2. **High MAPE (180%):** Percentage errors are huge.
3. **Inconsistent response to scenarios:** Price/promo don't change predictions much.
4. **Large max error (12,660 units):** Occasional wildly wrong predictions.

### ✅ What IS Working:
1. **MAE = 11.48:** Not terrible for absolute error given the data structure.
2. **56% within ±5 units:** Just over half predictions are "close."
3. **Model trains without errors:** Pipeline works technically.
4. **Streamlit app runs:** Predictions are generated (even if not accurate).

---

## How to Improve the Model

### Short Term (Data-Only)
1. **Use real competitor prices** instead of random variations
2. **Derive inventory from actual data** (e.g., from stock movements)
3. **Use actual promotion dates** from the dataset or external source
4. **Add product category** from `Description` field

### Medium Term (Feature Engineering)
1. **Aggregate data by day/product** instead of using raw transactions
2. **Add lagged features** (sales from previous day, week, month)
3. **Calculate price elasticity** per product
4. **Create interaction features** (price × promotion, holiday × day_of_week)

### Long Term (Data Collection)
1. **Collect real data:**
   - Actual competitor prices
   - Inventory levels
   - Marketing spend/campaigns
   - Customer sentiment/reviews
2. **Use time-series models** (ARIMA, Prophet, LSTM) if data is seasonal
3. **Build separate models per product category** (not one generic model)

---

## Conclusion

**Current Status:** 🔴 **Model has poor predictive power**
- R² = 0.0007 means it explains almost none of the variance
- MAPE = 180% means it's inaccurate for real forecasting
- However, it's "good enough" for demonstrations and generates predictions

**For Production:** ⚠️ **Not recommended** in its current state
- Too inaccurate for serious pricing decisions
- Needs better features and data

**For Learning/Demo:** ✅ **Works fine**
- Shows the ML pipeline in action
- Demonstrates model training, prediction, and Streamlit integration

---

## Next Steps

1. **Immediate:** Run `python 3_test_model.py` to see current performance
2. **Short-term:** Improve features using actual data fields
3. **Medium-term:** Re-train with better features and evaluate
4. **Long-term:** Collect/incorporate real competitor and promotional data
