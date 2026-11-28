import pandas as pd

base = r'd:\Final_Year_Project_Merge\Inventory_management-main\Inventory_management-main\data_set'

df = pd.read_csv(base + r'\data.csv')
print("=== Columns:", list(df.columns))
print("\n=== First 5 rows:")
print(df.head(5).to_string())
print("\n=== Most repeated product_names:")
print(df['product_name'].value_counts().head(10))
print("\n=== Sample rows with same product_name but different product_id:")
dup_names = df[df.duplicated(subset=['product_name'], keep=False)]
print(dup_names.sort_values('product_name').head(10).to_string())
