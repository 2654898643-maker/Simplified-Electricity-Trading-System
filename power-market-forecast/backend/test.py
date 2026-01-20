# backend/test_raw.py
import os
import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "electricity_data.csv")
print("CSV 路径:", DATA_PATH)

print("\n--- 文件前 10 行原始文本 ---")
with open(DATA_PATH, "r", encoding="utf-8", errors="ignore") as f:
    for i in range(10):
        line = f.readline()
        if not line:
            break
        print(repr(line))

print("\n--- 用 pandas 读出来的前 5 行（带列名）---")
df = pd.read_csv(DATA_PATH)
print(df.head())
print("\n列名：", list(df.columns))