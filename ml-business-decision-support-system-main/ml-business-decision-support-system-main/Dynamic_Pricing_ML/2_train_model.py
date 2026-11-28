import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

print("Starting model training with improved feature engineering...")

RANDOM_STATE = 42
DATA_PATH = os.path.join(os.path.dirname(__file__), 'online_retail_II.xlsx')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'demand_model_pipeline.pkl')
FEATURE_IMPORTANCE_PATH = os.path.join(os.path.dirname(__file__), 'feature_importance.csv')

SEASON_MAP = {
    12: 'winter', 1: 'winter', 2: 'winter',
    3: 'spring', 4: 'spring', 5: 'spring',
    6: 'summer', 7: 'summer', 8: 'summer',
    9: 'fall', 10: 'fall', 11: 'fall'
}


def safe_smape(y_true, y_pred):
    denominator = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return 100 * np.mean(2.0 * np.abs(y_pred - y_true) / denominator)


def filtered_mape(y_true, y_pred, min_actual=1.0):
    denominator = np.where(np.abs(y_true) < min_actual, min_actual, np.abs(y_true))
    return 100 * np.mean(np.abs((y_true - y_pred) / denominator))


def season_from_month(month: int) -> str:
    return SEASON_MAP.get(month, 'other')


def extract_category(desc):
    if pd.isna(desc):
        return 'other'
    desc_lower = str(desc).lower()
    for keyword, category in {
        'lights': 'lights', 'candle': 'lights', 'holder': 'decor', 'vase': 'decor', 'frame': 'decor',
        'picture': 'decor', 'jumbo': 'toys', 'toy': 'toys', 'doll': 'toys', 'game': 'toys',
        'bag': 'bags', 'backpack': 'bags', 'purse': 'bags', 'mug': 'kitchen', 'cup': 'kitchen',
        'bowl': 'kitchen', 'plate': 'kitchen', 'spoon': 'kitchen', 'fork': 'kitchen', 'knife': 'kitchen',
        'bottle': 'kitchen', 'tea': 'kitchen', 'coffee': 'kitchen', 'wall': 'art', 'poster': 'art',
        'print': 'art', 'sticker': 'art', 'stocking': 'seasonal', 'christmas': 'seasonal', 'halloween': 'seasonal'
    }.items():
        if keyword in desc_lower:
            return category
    return 'other'


def add_rolling_product_demand(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby(['product_id', 'transaction_date'], as_index=False)['Quantity']
        .sum()
        .rename(columns={'Quantity': 'daily_demand'})
    )
    daily = daily.sort_values(['product_id', 'transaction_date'])
    daily['rolling_avg_demand'] = (
        daily.groupby('product_id')['daily_demand']
        .rolling(7, min_periods=1)
        .mean()
        .shift(1)
        .fillna(0)
        .reset_index(level=0, drop=True)
    )
    return df.merge(
        daily[['product_id', 'transaction_date', 'rolling_avg_demand']],
        on=['product_id', 'transaction_date'],
        how='left'
    )


def load_and_engineer_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0) & (df['Customer ID'].notna())]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['transaction_date'] = df['InvoiceDate'].dt.floor('D')
    df['product_id'] = df['StockCode'].astype(str)
    df['description_length'] = df['Description'].fillna('').str.len()
    df['day_of_week'] = df['InvoiceDate'].dt.dayofweek
    df['month'] = df['InvoiceDate'].dt.month
    df['quarter'] = df['InvoiceDate'].dt.quarter
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['season'] = df['month'].apply(season_from_month)
    df['is_holiday_season'] = df['month'].isin([11, 12]).astype(int)
    df['product_category'] = df['Description'].apply(extract_category)

    df = add_rolling_product_demand(df)

    product_stats = df.groupby('product_id').agg({
        'Price': ['mean', 'std', 'min', 'max'],
        'Quantity': ['mean', 'std', 'sum'],
        'Customer ID': 'count'
    }).reset_index()
    product_stats.columns = [
        'product_id', 'avg_price', 'price_std', 'price_min', 'price_max',
        'avg_quantity', 'qty_std', 'total_qty', 'num_transactions'
    ]
    df = df.merge(product_stats, on='product_id', how='left')

    rng = np.random.default_rng(RANDOM_STATE)
    df['competitor_price'] = df['avg_price'] * (1 + rng.normal(0, 0.05, len(df)))
    df['competitor_price'] = df['competitor_price'].clip(lower=0.01)

    customer_stats = df.groupby('Customer ID').agg({
        'Invoice': 'count',
        'Quantity': 'sum',
        'Price': 'mean'
    }).reset_index()
    customer_stats.columns = ['Customer ID', 'customer_transactions', 'customer_total_qty', 'customer_avg_price']
    df = df.merge(customer_stats, on='Customer ID', how='left')

    country_stats = df.groupby('Country').agg({'Quantity': 'mean'}).reset_index()
    country_stats.columns = ['Country', 'country_avg_qty']
    df = df.merge(country_stats, on='Country', how='left')

    product_first_sale = df.groupby('product_id')['InvoiceDate'].min().reset_index()
    product_first_sale.columns = ['product_id', 'product_first_sale']
    df = df.merge(product_first_sale, on='product_id', how='left')
    df['days_since_product_launch'] = (df['InvoiceDate'] - df['product_first_sale']).dt.days.clip(lower=0)

    df['price_difference'] = df['Price'] - df['competitor_price']
    df['price_ratio'] = df['Price'] / (df['competitor_price'] + 1e-8)
    df['inventory_ratio'] = df['customer_total_qty'] / (df['customer_total_qty'] + df['avg_quantity'] + 1)

    return df


try:
    df = load_and_engineer_data(DATA_PATH)
    print(f"Loaded UCI Online Retail II dataset with {len(df)} rows.")

    df['units_sold'] = df['Quantity']

    for col, lower_q, upper_q in [
        ('units_sold', 0.01, 0.99),
        ('Price', 0.01, 0.99),
        ('competitor_price', 0.01, 0.99)
    ]:
        lower = df[col].quantile(lower_q)
        upper = df[col].quantile(upper_q)
        df = df[(df[col] >= lower) & (df[col] <= upper)]

    print(f"Filtered dataset to {len(df)} rows after light outlier removal")

    df = df.sort_values('InvoiceDate').reset_index(drop=True)

    numerical_features = [
        'day_of_week', 'month', 'quarter', 'is_weekend', 'is_holiday_season',
        'description_length', 'Price', 'competitor_price', 'price_difference',
        'price_ratio', 'avg_quantity', 'num_transactions', 'customer_transactions',
        'customer_total_qty', 'customer_avg_price', 'country_avg_qty',
        'days_since_product_launch', 'inventory_ratio', 'rolling_avg_demand'
    ]
    categorical_features = ['product_category', 'Country', 'season']

    df_final = df[numerical_features + categorical_features + ['units_sold']].copy()
    df_final = df_final.fillna(df_final.median(numeric_only=True))
    df_final[categorical_features] = df_final[categorical_features].fillna('Unknown')

    train_size = int(len(df_final) * 0.8)
    train_df = df_final.iloc[:train_size]
    test_df = df_final.iloc[train_size:]

    X_train = train_df[numerical_features + categorical_features]
    y_train = np.log1p(train_df['units_sold'])
    X_test = test_df[numerical_features + categorical_features]
    y_test = test_df['units_sold']

    print(f"Training rows: {len(X_train)}, Test rows: {len(X_test)}")

except Exception as e:
    print(f"Error loading or engineering dataset: {e}")
    raise

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=float), categorical_features)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

print("\nRunning time-based cross validation...")
tscv = TimeSeriesSplit(n_splits=5)
cv_mse = cross_val_score(model, X_train, y_train, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
cv_mae = cross_val_score(model, X_train, y_train, cv=tscv, scoring='neg_mean_absolute_error', n_jobs=-1)
print(f"CV RMSE (log scale): {np.sqrt(-cv_mse.mean()):.4f} ± {np.sqrt(cv_mse.std()):.4f}")
print(f"CV MAE (log scale): {(-cv_mae.mean()):.4f} ± {cv_mae.std():.4f}")

val_split = int(len(X_train) * 0.8)
X_train_fit, X_val = X_train.iloc[:val_split], X_train.iloc[val_split:]
y_train_fit, y_val = y_train.iloc[:val_split], y_train.iloc[val_split:]

print("\nTraining the final model on the training portion...")
model.fit(
    X_train_fit,
    y_train_fit,
    regressor__verbose=False
)

print("\nEvaluating on the holdout test set...")
y_pred_log = model.predict(X_test)
y_pred = np.expm1(y_pred_log)
y_pred = np.maximum(0, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
smape = safe_smape(y_test.values, y_pred)
filtered_mape_value = filtered_mape(y_test.values, y_pred)
median_ae = np.median(np.abs(y_test.values - y_pred))

print("\n" + "=" * 60)
print("FINAL TEST METRICS")
print("=" * 60)
print(f"R²:                {r2:.4f}")
print(f"RMSE:              {rmse:.4f}")
print(f"MAE:               {mae:.4f}")
print(f"Median AE:         {median_ae:.4f}")
print(f"SMAPE:             {smape:.2f}%")
print(f"Filtered MAPE:     {filtered_mape_value:.2f}%")
print("=" * 60)

feature_names = model.named_steps['preprocessor'].get_feature_names_out()
feature_importances = model.named_steps['regressor'].feature_importances_
fi_df = pd.DataFrame({'feature': feature_names, 'importance': feature_importances})
fi_df = fi_df.sort_values('importance', ascending=False)
fi_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
print('\nTop model features by importance:')
print(fi_df.head(20).to_string(index=False))
print(f'\nFeature importances saved to {FEATURE_IMPORTANCE_PATH}')

joblib.dump(model, MODEL_PATH)
print(f"\nSuccessfully trained and saved model to '{MODEL_PATH}'")
