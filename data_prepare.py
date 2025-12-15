import pandas as pd
import json
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import os

# -------------------------- 配置路径（适配PythonProject2） --------------------------
DATA_PATH = r"D:\pzc\Pycharm\pzcpycharm\PythonProject\SOUREdata\wuzhong-data\MUS\Musdata_analyzed.csv"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))  # 当前文件所在目录（PythonProject2/CodonTransformer）
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "scaler_4metrics.pkl")
TRAIN_SAVE_PATH = os.path.join(PROJECT_ROOT, "data", "train_data_4metrics.json")
VAL_SAVE_PATH = os.path.join(PROJECT_ROOT, "data", "val_data_4metrics.json")
TEST_SIZE = 0.2
METRIC_COLS = ["CAI", "CSI", "TAI", "RCF"]  # 四指标

# 加载指标计算函数
from CodonEvaluation import METRIC_FUNCTIONS


# -------------------------- 工具函数 --------------------------
def create_dir_if_not_exists(dir_path):
    """创建文件夹（不存在则创建）"""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print(f"📁 创建文件夹：{dir_path}")


# -------------------------- 主流程 --------------------------
def main():
    # 1. 创建必要文件夹
    create_dir_if_not_exists(os.path.dirname(SCALER_PATH))  # models文件夹
    create_dir_if_not_exists(os.path.dirname(TRAIN_SAVE_PATH))  # data文件夹

    # 2. 加载原始数据
    print(f"📥 加载原始数据：{DATA_PATH}")
    try:
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_PATH, encoding="gbk")
    print(f"✅ 原始数据共 {len(df)} 条")

    # 3. 筛选有效数据（序列有效+指标达标）
    valid_data = []
    invalid_count = 0
    for idx, row in df.iterrows():
        # 3.1 过滤无效DNA序列
        dna = str(row["dna"]).strip().upper()
        if not all(base in "ATCG" for base in dna) or len(dna) % 3 != 0 or len(dna) == 0:
            invalid_count += 1
            continue

        # 3.2 计算四指标
        metrics = {}
        valid_metric = True
        for metric in METRIC_COLS:
            func = METRIC_FUNCTIONS[metric]
            val = func(dna)
            if np.isnan(val):
                valid_metric = False
                break
            metrics[metric] = val

        if not valid_metric:
            invalid_count += 1
            continue

        # 3.3 应用筛选条件：CAI≥0.5，CSI≥0.35，RCF≥0.7，TAI≥0.2
        if (metrics["CAI"] >= 0.75 and
                metrics["CSI"] >= 0.8 and
                metrics["RCF"] >= 0.96 and
                metrics["TAI"] >= 0.27):
            valid_data.append({
                "dna": dna,
                "raw_metrics": [metrics["CAI"], metrics["CSI"], metrics["TAI"], metrics["RCF"]]
            })

    # 4. 数据有效性检查
    print(f"📊 数据筛选结果：")
    print(f"   - 原始数据：{len(df)} 条")
    print(f"   - 无效数据：{invalid_count} 条（非法序列/指标无效）")
    print(f"   - 有效数据：{len(valid_data)} 条")
    if len(valid_data) == 0:
        raise ValueError("❌ 无符合条件的有效数据，请放宽筛选阈值！")

    # 5. 指标标准化（缩放到[0,1]）
    print(f"🔧 标准化四指标...")
    raw_metrics = [d["raw_metrics"] for d in valid_data]
    scaler = MinMaxScaler()
    scaled_metrics = scaler.fit_transform(raw_metrics)

    # 保存标准化器
    joblib.dump(scaler, SCALER_PATH)
    print(f"✅ 标准化器已保存到：{SCALER_PATH}")

    # 6. 补充标准化后指标到数据中
    for i in range(len(valid_data)):
        valid_data[i]["scaled_metrics"] = scaled_metrics[i].tolist()

    # 7. 划分训练/验证集
    train_set, val_set = train_test_split(valid_data, test_size=TEST_SIZE, random_state=42)
    print(f"� split 训练集：{len(train_set)} 条，验证集：{len(val_set)} 条")

    # 8. 保存数据
    with open(TRAIN_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(train_set, f, indent=2)
    with open(VAL_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(val_set, f, indent=2)

    print(f"\n🎉 数据准备完成！")
    print(f"   - 训练集：{TRAIN_SAVE_PATH}")
    print(f"   - 验证集：{VAL_SAVE_PATH}")
    print(f"   - 示例指标（第一条数据）：{[round(x, 4) for x in train_set[0]['scaled_metrics']]}")


if __name__ == "__main__":
    main()