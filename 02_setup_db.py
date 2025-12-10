import sqlite3

# 1. Connect to a local database (will be created automatically if it doesn't exist)
conn = sqlite3.connect("example.db")
cursor = conn.cursor()

# 2. Create a mock Sales table
cursor.execute("""
    CREATE TABLE IF NOT EXISTS Sales (
        id INTEGER PRIMARY KEY,
        product_name TEXT,
        quantity INTEGER,
        amount REAL,
        customer_name TEXT,
        sale_date TEXT
)
""")

# 3. Insert some data
data = [
    (1, "SAP HANA License", 2, 50000.0, "Company A", "2023-10-01"),
    (2, "SAP Fiori Implementation", 1, 12000.0, "Company B", "2023-10-05"),
    (3, "Consulting Service", 10, 2000.0, "Company A", "2023-10-06"),
    (4, "Cloud Hosting", 5, 500.0, "Company C", "2023-10-10"),
]

cursor.executemany("INSERT OR IGNORE INTO Sales VALUES (?, ?, ?, ?, ?, ?)", data)
conn.commit()

# 4. Verify that the data has been inserted correctly
print("=== Current Data in Database ===")
rows = cursor.execute("""SELECT * from  Sales""").fetchall()
for row in rows:
    print(row)

conn.close()
