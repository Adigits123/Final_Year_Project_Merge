import pandas as pd, os

base = r'd:\Final_Year_Project_Merge\Inventory_management-main\Inventory_management-main\data_set'

for fname in ['data.csv', 'data_random.csv', 'inventory_management_2587_entries.csv']:
    df = pd.read_csv(os.path.join(base, fname))
    print(f"=== {fname} ===")
    print(f"  Rows              : {len(df)}")
    print(f"  Unique product_id : {df['product_id'].nunique()}")
    print(f"  Unique names      : {df['product_name'].nunique()}")
    print(f"  Duplicate names   : {df['product_name'].duplicated().sum()}")
    print(f"  Sample rows:")
    print(df.head(3).to_string())
    print()
