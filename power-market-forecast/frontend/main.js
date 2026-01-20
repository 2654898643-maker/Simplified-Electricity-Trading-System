const BASE_URL = "http://localhost:5000/api";

const btnTrain = document.getElementById("btn-train");
const trainInfo = document.getElementById("train-info");
const trainLoading = document.getElementById("train-loading");

const maeSpan = document.getElementById("mae");
const rmseSpan = document.getElementById("rmse");
const mapeSpan = document.getElementById("mape");
const r2Span = document.getElementById("r2");
const nTrainSpan = document.getElementById("n-train");
const nTestSpan = document.getElementById("n-test");
const lastTrainTimeSpan = document.getElementById("last-train-time");

const predictForm = document.getElementById("predict-form");
const predictResult = document.getElementById("predict-result");

// 初始化图表
const mainChart = echarts.init(document.getElementById("main-chart"));
const scatterChart = echarts.init(document.getElementById("scatter-chart"));

let lastTimeseries = null;

// 主折线图基础配置
const mainOption = {
    tooltip: {
        trigger: "axis"
    },
    legend: {
        data: ["真实负荷", "预测负荷"]
    },
    toolbox: {
        feature: {
            saveAsImage: {},
            dataZoom: { yAxisIndex: "none" },
            restore: {}
        }
    },
    dataZoom: [
        {
            type: "inside",
            xAxisIndex: 0
        },
        {
            type: "slider",
            xAxisIndex: 0
        }
    ],
    grid: {
        left: 50,
        right: 20,
        top: 40,
        bottom: 60
    },
    xAxis: {
        type: "category",
        data: [],
        axisLabel: {
            formatter: function (value) {
                // 只显示日期和小时
                return value.slice(5, 16);
            }
        }
    },
    yAxis: {
        type: "value",
        name: "负荷"
    },
    series: [
        {
            name: "真实负荷",
            type: "line",
            data: [],
            smooth: true,
            lineStyle: { width: 2 }
        },
        {
            name: "预测负荷",
            type: "line",
            data: [],
            smooth: true,
            lineStyle: { width: 2, type: "dashed" }
        }
    ]
};
mainChart.setOption(mainOption);

// 散点图基础配置（真实 vs 预测）
const scatterOption = {
    tooltip: {
        trigger: "item",
        formatter: (params) =>
            `真实负荷：${params.value[0].toFixed(1)}<br/>预测负荷：${params.value[1].toFixed(1)}`
    },
    grid: {
        left: 55,
        right: 20,
        top: 40,
        bottom: 40
    },
    xAxis: {
        type: "value",
        name: "真实负荷"
    },
    yAxis: {
        type: "value",
        name: "预测负荷"
    },
    series: [
        {
            name: "样本点",
            type: "scatter",
            symbolSize: 4,
            data: [],
            itemStyle: {
                color: "#409eff"
            }
        },
        {
            // y = x 参考线
            name: "y = x",
            type: "line",
            data: [],
            lineStyle: {
                type: "dashed",
                color: "#909399"
            },
            showSymbol: false
        }
    ]
};
scatterChart.setOption(scatterOption);

// 工具函数：更新指标显示
function updateMetrics(metrics, nTrain, nTest) {
    if (!metrics) return;
    maeSpan.textContent = metrics.MAE.toFixed(3);
    rmseSpan.textContent = metrics.RMSE.toFixed(3);
    mapeSpan.textContent = metrics.MAPE.toFixed(2);
    r2Span.textContent = metrics.R2.toFixed(3);
    if (typeof nTrain === "number") nTrainSpan.textContent = nTrain;
    if (typeof nTest === "number") nTestSpan.textContent = nTest;
    lastTrainTimeSpan.textContent = new Date().toLocaleString();
}

// 更新主折线图
function updateMainChart(ts) {
    if (!ts || !ts.timestamp) return;
    mainChart.setOption({
        xAxis: { data: ts.timestamp },
        series: [
            { data: ts.y_true },
            { data: ts.y_pred }
        ]
    });
}

// 更新散点图（真实 vs 预测）
function updateScatterChart(ts) {
    if (!ts || !ts.y_true) return;
    const scatterData = ts.y_true.map((yTrue, i) => [
        yTrue,
        ts.y_pred[i]
    ]);

    // 计算轴范围以绘制 y=x 参考线
    const allVals = ts.y_true.concat(ts.y_pred);
    const minVal = Math.min(...allVals);
    const maxVal = Math.max(...allVals);

    scatterChart.setOption({
        xAxis: {
            min: minVal,
            max: maxVal
        },
        yAxis: {
            min: minVal,
            max: maxVal
        },
        series: [
            {
                name: "样本点",
                data: scatterData
            },
            {
                name: "y = x",
                data: [
                    [minVal, minVal],
                    [maxVal, maxVal]
                ]
            }
        ]
    });
}

// 训练按钮
btnTrain.addEventListener("click", async () => {
    trainLoading.classList.remove("d-none");
    btnTrain.disabled = true;
    btnTrain.textContent = "训练中...";

    try {
        const resp = await fetch(`${BASE_URL}/train`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: "{}"
        });
        const data = await resp.json();
        if (data.status === "ok") {
            trainInfo.textContent = `训练完成，训练样本数：${data.n_train}，测试样本数：${data.n_test}`;
            updateMetrics(data.metrics, data.n_train, data.n_test);
            await loadTimeseries();
        } else {
            trainInfo.textContent =
                "训练失败：" + (data.message || "未知错误");
        }
    } catch (err) {
        console.error(err);
        trainInfo.textContent =
            "训练出错，请检查后端是否启动或网络是否正常。";
    } finally {
        trainLoading.classList.add("d-none");
        btnTrain.disabled = false;
        btnTrain.textContent = "训练模型";
    }
});

// 加载最近一次训练的时序数据
async function loadTimeseries() {
    try {
        const resp = await fetch(`${BASE_URL}/timeseries`);
        const data = await resp.json();
        if (data.status === "ok") {
            const ts = data.data;
            lastTimeseries = ts;
            updateMainChart(ts);
            updateScatterChart(ts);
        }
    } catch (err) {
        console.error("加载时序数据失败：", err);
    }
}

// 单点预测
predictForm.addEventListener("submit", async (e) => {
    e.preventDefault();

    const tsInput = document.getElementById("timestamp").value;
    if (!tsInput) {
        alert("请填写时间");
        return;
    }
    const timestamp = tsInput.replace("T", " ") + ":00";

    const payload = {
        timestamp,
        temperature: parseFloat(
            document.getElementById("temperature").value
        )
    };

    try {
        const resp = await fetch(`${BASE_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (data.status === "ok") {
            predictResult.textContent = data.prediction.toFixed(2);
        } else {
            alert("预测失败：" + (data.message || ""));
        }
    } catch (err) {
        console.error(err);
        alert("预测请求出错，请检查后端是否启动。");
    }
});

// 页面首次加载时，自动拉取一次时序数据并绘图
window.addEventListener("load", async () => {
    await loadTimeseries();
});

// 自适应窗口大小
window.addEventListener("resize", () => {
    mainChart.resize();
    scatterChart.resize();
});