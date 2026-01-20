# backend/data_loader.py
import os
import pandas as pd

# 数据文件路径
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "electricity_data.csv")

def load_data() -> pd.DataFrame:
    """
    从 CSV 读取数据，并整理成：
    ['timestamp', 'load', 'temperature']
    其中:
    - timestamp: 小时级时间戳
    - load: 负荷
    - temperature: 温度 T
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"找不到数据文件：{DATA_PATH}")

    # 读原始 CSV
    raw = pd.read_csv(DATA_PATH)

    # 只保留我们需要的 4 列
    # 原始列名: Date, Hour, load, T
    df = raw[["Date", "Hour", "load", "T"]].copy()

    # 统一重命名
    df.rename(columns={
        "Date": "date",
        "Hour": "hour",
        "T": "temperature"
    }, inplace=True)

    # 构造按小时的 timestamp（hour 是 1~24，要减 1 变成 0~23）
    df["timestamp"] = (
        pd.to_datetime(df["date"].astype(str)) +
        pd.to_timedelta(df["hour"] - 1, unit="h")
    )

    # 转成数值类型，错误的值转成 NaN
    df["load"] = pd.to_numeric(df["load"], errors="coerce")
    df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")

    # 只保留我们后面要用的列
    df = df[["timestamp", "load", "temperature"]]

    # 删除 load 或 temperature 为空的行
    df = df.dropna(subset=["load", "temperature"])

    # 按时间排序，重排索引
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df