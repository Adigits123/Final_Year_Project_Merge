import pandas as pd
import os

base = r'd:\Final_Year_Project_Merge\Inventory_management-main\Inventory_management-main\data_set'

for fname in ['data.bak.csv', 'data_random.bak.csv', 'inventory_management_2587_entries.bak.csv']:
    path = os.path.join(base, fname)
    df = pd.read_csv(path)
    print(f"=== {fname} ===")
    print(f"  Rows: {len(df)}")
    print(f"  Unique product_names: {df['product_name'].nunique()}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  First 3 rows:")
    print(df.head(3).to_string())
    print()
