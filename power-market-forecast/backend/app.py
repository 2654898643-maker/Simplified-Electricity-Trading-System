# backend/app.py
import os
from flask import Flask, request, jsonify
from flask_cors import CORS

from data_loader import load_data
from model import train_model, predict_single, get_latest_timeseries

# 让 Flask 同时服务前端静态文件
# static_folder="../frontend"：相对 backend 目录，刚好就是 ../frontend
app = Flask(
    __name__,
    static_folder="../frontend",
    static_url_path=""
)
CORS(app)  # 方便以后你单独开前端时跨域，这里保留没问题


# ------------- 前端页面 ------------- #
@app.route("/")
def index_page():
    """访问 http://127.0.0.1:5000 时返回前端首页"""
    return app.send_static_file("index.html")


# ------------- API 接口 ------------- #
@app.route("/api/train", methods=["POST"])
def api_train():
    """
    触发模型训练。
    """
    df = load_data()
    result = train_model(df)
    return jsonify({
        "status": "ok",
        "message": "model trained",
        "metrics": result["metrics"],
        "n_train": result["n_train"],
        "n_test": result["n_test"],
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    单点预测接口。
    请求 JSON 示例：
    {
        "timestamp": "2004-01-01 10:00:00",
        "temperature": 37.5
    }
    """
    data = request.get_json()
    if data is None:
        return jsonify({"status": "error", "message": "no json body"}), 400

    try:
        pred = predict_single(data)
        return jsonify({
            "status": "ok",
            "prediction": pred
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route("/api/timeseries", methods=["GET"])
def api_timeseries():
    """
    返回最近一次训练的真实 vs 预测时序数据。
    """
    ts = get_latest_timeseries()
    if not ts["timestamp"]:
        # 若尚未训练，则自动训练一次
        df = load_data()
        train_model(df)
        ts = get_latest_timeseries()

    return jsonify({
        "status": "ok",
        "data": ts
    })


if __name__ == "__main__":
    # 开发阶段直接运行
    app.run(host="0.0.0.0", port=5000, debug=True)
    