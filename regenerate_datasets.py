"""
Regenerate all 3 inventory datasets with 2587 unique product names each.
No duplicate product names anywhere in any file.
"""

import pandas as pd
import numpy as np
import random
import shutil
import os
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Build 2587+ unique product names using base products x brands x sizes
# ---------------------------------------------------------------------------

base_products = [
    "Rice", "Wheat Flour", "Sugar", "Salt", "Cooking Oil", "Sunflower Oil",
    "Olive Oil", "Mustard Oil", "Coconut Oil", "Palm Oil",
    "Milk", "Butter", "Cheese", "Yogurt", "Cream", "Ghee", "Paneer",
    "Bread", "Biscuits", "Cookies", "Crackers", "Wafers", "Rusk",
    "Noodles", "Pasta", "Spaghetti", "Macaroni", "Vermicelli", "Semolina",
    "Oats", "Cornflakes", "Cereal", "Muesli", "Granola", "Poha",
    "Coffee", "Tea", "Green Tea", "Herbal Tea", "Cocoa Powder",
    "Juice", "Orange Juice", "Apple Juice", "Mango Juice", "Grape Juice",
    "Pineapple Juice", "Tomato Juice", "Lemon Juice", "Mixed Fruit Juice",
    "Bottled Water", "Sparkling Water", "Soft Drink", "Cola", "Lemonade",
    "Energy Drink", "Sports Drink", "Coconut Water",
    "Tomato Paste", "Tomato Sauce", "Ketchup", "Mayonnaise", "Mustard",
    "Soy Sauce", "Vinegar", "Hot Sauce", "BBQ Sauce", "Chili Sauce",
    "Pesto", "Jam", "Honey", "Peanut Butter", "Nutella", "Marmalade",
    "Chocolate Bar", "Candy", "Gummies", "Chewing Gum", "Popcorn",
    "Chips", "Crisps", "Pretzels", "Tortilla Chips", "Puffed Rice",
    "Ice Cream", "Frozen Yogurt", "Sorbet",
    "Frozen Peas", "Frozen Corn", "Frozen Berries", "Frozen Fish",
    "Detergent", "Laundry Powder", "Fabric Softener", "Bleach",
    "Dishwash Liquid", "Floor Cleaner", "Toilet Cleaner", "Glass Cleaner",
    "Disinfectant Spray", "All Purpose Cleaner",
    "Hand Sanitizer", "Handwash", "Soap", "Body Wash", "Face Wash",
    "Shampoo", "Conditioner", "Hair Mask", "Hair Oil", "Dry Shampoo",
    "Moisturizer", "Sunscreen", "Face Cream", "Eye Cream", "Toner",
    "Deodorant", "Perfume", "Body Lotion", "Talcum Powder",
    "Toothpaste", "Toothbrush", "Mouthwash", "Dental Floss",
    "Shaving Cream", "Shaving Gel", "Aftershave",
    "Cotton Pads", "Cotton Buds", "Wet Wipes", "Sanitary Pads",
    "Tissue Paper", "Toilet Paper", "Paper Towels", "Napkins",
    "Garbage Bags", "Zip Lock Bags", "Cling Film", "Aluminium Foil",
    "Baking Powder", "Baking Soda", "Yeast", "Vanilla Extract",
    "Corn Starch", "Icing Sugar", "Brown Sugar", "Caster Sugar",
    "Cinnamon", "Turmeric", "Cumin", "Coriander", "Black Pepper",
    "Red Chili Powder", "Paprika", "Oregano", "Basil", "Thyme",
    "Rosemary", "Bay Leaves", "Cardamom", "Cloves", "Nutmeg",
    "Mixed Spice", "Curry Powder", "Garam Masala",
    "Chickpeas", "Lentils", "Black Beans", "Kidney Beans",
    "Soya Beans", "Split Peas", "Mung Beans",
    "Cashews", "Almonds", "Peanuts", "Walnuts", "Pistachios",
    "Raisins", "Dates", "Dried Apricots", "Dried Cranberries",
    "Flaxseed", "Chia Seeds", "Sunflower Seeds", "Pumpkin Seeds",
    "Sesame Seeds", "Hemp Seeds",
    "Protein Powder", "Whey Protein", "Vitamin C", "Vitamin D",
    "Multivitamin", "Omega 3", "Calcium Tablets", "Iron Tablets",
    "Probiotic", "Collagen Supplement",
    "Baby Food", "Baby Cereal", "Formula Milk",
    "Pet Food", "Cat Food", "Dog Food",
    "Apple Cider Vinegar", "Coconut Vinegar", "Balsamic Vinegar",
    "Quinoa", "Barley", "Millet", "Buckwheat", "Wild Rice",
    "Basmati Rice", "Jasmine Rice", "Brown Rice", "Arborio Rice",
    "Penne", "Fettuccine", "Lasagne", "Rigatoni", "Fusilli",
    "Tomato Ketchup", "Sriracha Sauce", "Worcestershire Sauce",
    "Fish Sauce", "Oyster Sauce", "Hoisin Sauce", "Teriyaki Sauce",
    "Ranch Dressing", "Caesar Dressing", "Italian Dressing",
    "Olive Spread", "Avocado Spread", "Hummus", "Tahini",
    "Almond Milk", "Soy Milk", "Oat Milk", "Coconut Milk", "Rice Milk",
    "Cream Cheese", "Mozzarella", "Cheddar Cheese", "Feta Cheese",
    "Parmesan", "Gouda", "Brie", "Cottage Cheese",
    "Sour Cream", "Whipping Cream", "Condensed Milk", "Evaporated Milk",
    "Dark Chocolate", "Milk Chocolate", "White Chocolate",
    "Cooking Chocolate", "Chocolate Chips",
    "Lollipop", "Hard Candy", "Marshmallows", "Jelly Beans",
    "Protein Bar", "Granola Bar", "Cereal Bar", "Energy Bar",
    "Instant Coffee", "Ground Coffee", "Espresso Pods",
    "Black Tea", "Chamomile Tea", "Peppermint Tea", "Ginger Tea",
    "Instant Noodles", "Cup Noodles", "Rice Noodles", "Egg Noodles",
    "Canned Tuna", "Canned Salmon", "Canned Sardines", "Canned Mackerel",
    "Canned Tomatoes", "Canned Corn", "Canned Peas", "Canned Beans",
    "Canned Chickpeas", "Canned Lentils", "Canned Coconut Milk",
    "Tomato Puree", "Pasta Sauce", "Alfredo Sauce", "Pizza Sauce",
    "Chicken Stock", "Beef Stock", "Vegetable Stock",
    "Instant Soup", "Cup Soup", "Ramen",
    "Frozen Pizza", "Frozen Burger", "Frozen Fries", "Frozen Nuggets",
    "Shower Gel", "Bath Salt", "Bath Bomb", "Bubble Bath",
    "Lip Balm", "Lip Gloss", "Foundation", "Mascara", "Concealer",
    "Nail Polish", "Nail Polish Remover",
    "Insect Repellent", "Air Freshener", "Candle", "Incense Sticks",
    "Dish Soap", "Scrub Pad", "Sponge", "Rubber Gloves",
    "Shoe Polish", "Shoe Spray", "Stain Remover",
    "Stationery Set", "Notebook", "Pen Set", "Pencils",
    "Batteries", "Lightbulb", "Extension Cord",
    "Playing Cards", "Puzzle", "Board Game",
    "Sunglasses", "Umbrella", "Reusable Bag",
    "Mineral Water", "Distilled Water", "Flavoured Water",
    "Collagen Drink", "Probiotic Drink", "Kombucha",
    "Soda Water", "Tonic Water", "Ginger Beer",
    "Peanut Oil", "Sesame Oil", "Avocado Oil", "Grapeseed Oil",
    "Truffle Oil", "Chili Oil", "Garlic Oil",
    "Mango Pickle", "Lemon Pickle", "Mixed Pickle", "Chili Pickle",
    "Fruit Chutney", "Mint Chutney", "Tamarind Chutney",
    "Saffron", "Star Anise", "Fennel Seeds", "Fenugreek Seeds",
    "Mustard Seeds", "Cumin Seeds", "Carom Seeds",
]

sizes = [
    "25g", "50g", "75g", "100g", "125g", "150g", "175g", "200g",
    "250g", "300g", "350g", "400g", "450g", "500g", "600g", "700g",
    "750g", "800g", "900g", "1kg", "1.5kg", "2kg", "3kg", "5kg",
    "25ml", "50ml", "75ml", "100ml", "150ml", "175ml", "200ml",
    "250ml", "300ml", "330ml", "350ml", "400ml", "450ml", "500ml",
    "600ml", "700ml", "750ml", "800ml", "1L", "1.5L", "2L", "3L", "5L",
    "4pcs", "6pcs", "8pcs", "10pcs", "12pcs", "20pcs", "24pcs",
    "30pcs", "50pcs", "100pcs",
]

# Generate all base x size combinations
all_products = []
seen = set()
for product in base_products:
    for size in sizes:
        name = f"{product} {size}"
        if name not in seen:
            seen.add(name)
            all_products.append(name)

random.shuffle(all_products)
print(f"Total unique product names generated: {len(all_products)}")
assert len(all_products) >= 3587, f"Only {len(all_products)} products, need 3587"

# ---------------------------------------------------------------------------
# Helper to build a dataframe of n rows with realistic numeric data
# ---------------------------------------------------------------------------

def generate_dataset(product_names):
    n = len(product_names)
    names = product_names[:]
    random.shuffle(names)

    product_ids = [f"P{i+1:04d}" for i in range(n)]
    quantity_stock       = np.random.randint(10, 500, size=n).tolist()
    minimum_stock_level  = np.random.randint(10, 100, size=n).tolist()
    unit_price           = np.round(np.random.uniform(1.5, 150.0, size=n), 2)
    total_revenue        = np.round(unit_price * np.random.randint(50, 800, size=n), 2).tolist()

    start = datetime(2026, 1, 1)
    end   = datetime(2028, 12, 31)
    span  = (end - start).days
    expiry_dates = [
        (start + timedelta(days=random.randint(0, span))).strftime('%m/%d/%Y')
        for _ in range(n)
    ]

    df = pd.DataFrame({
        'product_id':          product_ids,
        'product_name':        names,
        'quantity_stock':      quantity_stock,
        'minimum_stock_level': minimum_stock_level,
        'total_revenue':       total_revenue,
        'expiry_date':         expiry_dates,
    })

    assert df['product_name'].duplicated().sum() == 0, "BUG: duplicate product names"
    assert df['product_id'].duplicated().sum()   == 0, "BUG: duplicate product IDs"
    return df

# ---------------------------------------------------------------------------
# Generate and save
# ---------------------------------------------------------------------------

base_dir = r'd:\Final_Year_Project_Merge\Inventory_management-main\Inventory_management-main\data_set'

df_2587 = generate_dataset(all_products[:2587])
df_1000 = generate_dataset(all_products[2587:3587])

files = {
    'data.csv':                              df_2587,
    'inventory_management_2587_entries.csv': df_2587.copy(),
    'data_random.csv':                       df_1000,
}

for fname, df in files.items():
    path = os.path.join(base_dir, fname)
    bak  = path.replace('.csv', '.original.csv')
    if os.path.exists(path) and not os.path.exists(bak):
        shutil.copy2(path, bak)
    df.to_csv(path, index=False)
    print(f"Saved {fname}: {len(df)} rows | duplicate product_names: {df['product_name'].duplicated().sum()}")

xlsx_path = os.path.join(base_dir, 'inventory_management_2587_entries.xlsx')
bak_xlsx  = xlsx_path.replace('.xlsx', '.original.xlsx')
if os.path.exists(xlsx_path) and not os.path.exists(bak_xlsx):
    shutil.copy2(xlsx_path, bak_xlsx)
df_2587.to_excel(xlsx_path, index=False)
print(f"Saved inventory_management_2587_entries.xlsx: {len(df_2587)} rows | duplicate product_names: {df_2587['product_name'].duplicated().sum()}")

print("\nDone. All 3 datasets now have 0 duplicate product names.")
