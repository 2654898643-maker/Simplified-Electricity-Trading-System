# backend/model.py
import os
import joblib
import pandas as pd
from typing import Dict, Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from evaluation import calc_mae, calc_rmse, calc_mape, calc_r2

MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved_model.joblib")

# 缓存最近一次训练的测试集时序结果，便于前端可视化
LATEST_TIMESERIES = {
    "timestamp": [],
    "y_true": [],
    "y_pred": [],
}

# 特征：温度 + 时间特征
FEATURE_COLUMNS = [
    "temperature",
    "hour",
    "dayofweek",
]

# 预测目标：负荷
TARGET_COLUMN = "load"

def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """从 timestamp 提取 hour, dayofweek 等特征"""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    return df

def train_model(df: pd.DataFrame) -> Dict[str, Any]:
    """训练模型并返回评估指标和部分预测序列"""
    global LATEST_TIMESERIES

    df = df.sort_values("timestamp").reset_index(drop=True)
    df = _add_time_features(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 按时间顺序划分训练集 / 测试集，避免未来信息泄露
    X_train, X_test, y_train, y_test, ts_train, ts_test = train_test_split(
        X, y, df["timestamp"], test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "MAE": calc_mae(y_test, y_pred),
        "RMSE": calc_rmse(y_test, y_pred),
        "MAPE": calc_mape(y_test, y_pred),
        "R2": calc_r2(y_test, y_pred),
    }

    # 保存模型
    joblib.dump(model, MODEL_PATH)

    # 缓存最近一次测试集的部分时序结果（最后 200 个点）
    last_n = 200
    LATEST_TIMESERIES = {
        "timestamp": ts_test.iloc[-last_n:].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
        "y_true": y_test.iloc[-last_n:].tolist(),
        "y_pred": y_pred[-last_n:].tolist(),
    }

    return {
        "metrics": metrics,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

def predict_single(payload: Dict[str, Any]) -> float:
    """
    单点负荷预测

    payload 示例:
    {
        "timestamp": "2004-01-01 10:00:00",
        "temperature": 37.5
    }
    """
    model = load_model()
    if model is None:
        raise RuntimeError("模型尚未训练，请先调用 /api/train 接口。")

    df = pd.DataFrame([payload])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = _add_time_features(df)

    X = df[FEATURE_COLUMNS]
    y_pred = model.predict(X)
    return float(y_pred[0])

def get_latest_timeseries() -> Dict[str, Any]:
    """返回最近一次训练的真实值与预测值序列（负荷）"""
    return LATEST_TIMESERIES