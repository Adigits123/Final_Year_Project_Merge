#!/usr/bin/env python3
"""
Generate a random inventory CSV shaped like the repo's data_set/data.csv.

Usage (from the repo root, venv active; stdlib only, nothing to install):
    python3 generate_data.py                    # 500 rows -> data_set/data_random.csv
    python3 generate_data.py -n 2000 -o my.csv  # custom size / output

It copies the column names from data_set/data.csv and fills each column with
plausible random values based on the column name. If that file isn't found,
it falls back to a generic inventory layout (see FALLBACK_COLUMNS).
"""
import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

FALLBACK_COLUMNS = [
    "Product ID", "Product Name", "Category", "Supplier", "Stock Quantity",
    "Reorder Level", "Unit Price", "Sales Volume", "Expiry Date", "Last Restock Date",
]

PRODUCTS = {
    "Dairy": ["Milk", "Yogurt", "Cheese", "Butter", "Paneer", "Curd"],
    "Bakery": ["Bread", "Bun", "Cake", "Cookies", "Croissant"],
    "Beverages": ["Juice", "Cola", "Tea", "Coffee", "Water", "Energy Drink"],
    "Snacks": ["Chips", "Namkeen", "Biscuits", "Popcorn", "Chocolate"],
    "Produce": ["Tomato", "Onion", "Potato", "Apple", "Banana", "Spinach"],
    "Household": ["Detergent", "Soap", "Dishwash", "Tissue", "Toothpaste"],
}
SUPPLIERS = ["FreshFarm Ltd", "Apex Traders", "Global Foods", "Sunrise Supply",
             "Metro Wholesale", "GreenLeaf Co", "PrimeMart Distributors"]
SIZES = ["250g", "500g", "1kg", "1L", "2L", "Pack of 6", "Pack of 12"]


def make_row_context(i):
    cat = random.choice(list(PRODUCTS))
    name = f"{random.choice(PRODUCTS[cat])} {random.choice(SIZES)}"
    price = round(random.uniform(0.5, 60), 2)
    stock = random.randint(0, 500)
    return {
        "i": i, "cat": cat, "name": name, "price": price, "stock": stock,
        "supplier": random.choice(SUPPLIERS),
        "sold": random.randint(0, 400),
        "reorder": random.randint(10, 100),
        "today": date.today(),
    }


def fake_value(col, ctx):
    c = col.lower().replace("_", " ").strip()
    today = ctx["today"]
    if "id" in c.split() or c.endswith(" id") or c in ("id", "sku", "product id", "item id"):
        return f"P{ctx['i']:05d}"
    if "name" in c or "product" in c or "item" in c or "description" in c:
        return ctx["name"]
    if "categor" in c or "type" in c or "department" in c:
        return ctx["cat"]
    if "supplier" in c or "vendor" in c:
        return ctx["supplier"]
    if "expir" in c or "best before" in c:
        return (today + timedelta(days=random.randint(-10, 180))).isoformat()
    if "restock" in c or "received" in c or "order date" in c or "date" in c:
        return (today - timedelta(days=random.randint(0, 120))).isoformat()
    if "reorder" in c or "threshold" in c or "min" in c:
        return ctx["reorder"]
    if "sold" in c or "sales" in c or "demand" in c or "units" in c:
        return ctx["sold"]
    if "stock" in c or "quantity" in c or "qty" in c or "inventory" in c:
        return ctx["stock"]
    if "revenue" in c or "total" in c:
        return round(ctx["price"] * ctx["sold"], 2)
    if "price" in c or "cost" in c or "mrp" in c:
        return ctx["price"]
    if "rating" in c:
        return round(random.uniform(1, 5), 1)
    if "discount" in c:
        return random.choice([0, 5, 10, 15, 20])
    if "location" in c or "warehouse" in c:
        return random.choice(["Warehouse A", "Warehouse B", "Store 1", "Store 2"])
    # unknown column: small random number so the CSV stays numeric-friendly
    return random.randint(1, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--rows", type=int, default=500)
    ap.add_argument("-o", "--out", default="data_set/data_random.csv")
    ap.add_argument("--template", default="data_set/data.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    tpl = Path(args.template)
    if tpl.exists():
        with tpl.open(newline="", encoding="utf-8-sig") as f:
            columns = next(csv.reader(f))
        print(f"Using columns from {tpl}: {columns}")
    else:
        columns = FALLBACK_COLUMNS
        print(f"{tpl} not found, using fallback columns: {columns}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for i in range(1, args.rows + 1):
            ctx = make_row_context(i)
            w.writerow([fake_value(c, ctx) for c in columns])
    print(f"Wrote {args.rows} rows to {out}")


if __name__ == "__main__":
    main()
