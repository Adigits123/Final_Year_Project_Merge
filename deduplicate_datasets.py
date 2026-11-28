"""
Deduplicate all 3 inventory datasets.

Strategy per product_name:
  - product_id         : keep the first (lowest) one
  - quantity_stock     : sum all entries (total stock across all records)
  - minimum_stock_level: take the max (most conservative restock threshold)
  - total_revenue      : sum all entries (total revenue across all records)
  - expiry_date        : keep the earliest (soonest-expiring batch is most urgent)

Backups of original files are saved as *.bak.csv / *.bak.xlsx before overwriting.
"""

import pandas as pd
import shutil
import os

base = r'd:\Final_Year_Project_Merge\Inventory_management-main\Inventory_management-main\data_set'

def deduplicate(df):
    before = len(df)
    
    df['expiry_date'] = pd.to_datetime(df['expiry_date'], dayfirst=False, errors='coerce')

    df_clean = (
        df.groupby('product_name', as_index=False)
          .agg(
              product_id           = ('product_id',           'first'),
              quantity_stock       = ('quantity_stock',       'sum'),
              minimum_stock_level  = ('minimum_stock_level',  'max'),
              total_revenue        = ('total_revenue',        'sum'),
              expiry_date          = ('expiry_date',          'min'),
          )
    )

    # Round numeric columns to 2 decimal places
    df_clean['total_revenue'] = df_clean['total_revenue'].round(2)

    # Format expiry_date back to original MM/DD/YYYY string format
    df_clean['expiry_date'] = df_clean['expiry_date'].dt.strftime('%m/%d/%Y')

    # Restore original column order
    df_clean = df_clean[['product_id', 'product_name', 'quantity_stock',
                          'minimum_stock_level', 'total_revenue', 'expiry_date']]

    # Re-assign clean sequential product IDs (P0001, P0002, ...)
    df_clean = df_clean.sort_values('product_name').reset_index(drop=True)
    df_clean['product_id'] = ['P{:04d}'.format(i+1) for i in range(len(df_clean))]

    after = len(df_clean)
    return df_clean, before, after


csv_files = [
    'data.csv',
    'data_random.csv',
    'inventory_management_2587_entries.csv',
]

for fname in csv_files:
    path = os.path.join(base, fname)
    bak  = path.replace('.csv', '.bak.csv')

    # Backup original
    shutil.copy2(path, bak)
    print(f"Backed up: {fname} -> {os.path.basename(bak)}")

    df = pd.read_csv(path)
    df_clean, before, after = deduplicate(df)
    df_clean.to_csv(path, index=False)

    removed = before - after
    print(f"  {fname}: {before} rows -> {after} rows  ({removed} duplicates removed)")
    print(f"  Duplicate product_names remaining: {df_clean.duplicated(subset=['product_name']).sum()}")
    print()

# Also handle the Excel file
xlsx_name = 'inventory_management_2587_entries.xlsx'
xlsx_path = os.path.join(base, xlsx_name)
xlsx_bak  = xlsx_path.replace('.xlsx', '.bak.xlsx')
shutil.copy2(xlsx_path, xlsx_bak)
print(f"Backed up: {xlsx_name} -> {os.path.basename(xlsx_bak)}")

df_xlsx = pd.read_excel(xlsx_path)
df_xlsx_clean, before, after = deduplicate(df_xlsx)
df_xlsx_clean.to_excel(xlsx_path, index=False)
removed = before - after
print(f"  {xlsx_name}: {before} rows -> {after} rows  ({removed} duplicates removed)")
print(f"  Duplicate product_names remaining: {df_xlsx_clean.duplicated(subset=['product_name']).sum()}")
print()

print("Done. All datasets are now duplicate-free.")
print("Original files backed up as .bak.csv / .bak.xlsx in the same folder.")
