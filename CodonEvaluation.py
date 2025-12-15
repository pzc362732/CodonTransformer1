from typing import Dict, List, Union
import numpy as np
import pandas as pd
import os
import subprocess
import re
import ssl
import sys

# 取消SSL验证
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""

# 从配置导入路径
from rl_config_enhanced_fixed import PATH_CONFIG, MFE_CONFIG

# 全局密码子权重字典
MOUSE_CODON_WEIGHTS = {
    "cai_weights": {},
    "csi_weights": {},
    "tai_weights": {},
    "codon2amino": {}
}


def safe_convert_to_float(value: Union[str, int, float], default: float = 0.0) -> float:
    """安全转换为浮点数，避免类型错误"""
    try:
        return float(value)
    except (ValueError, TypeError):
        print(f"⚠️  转换失败：{value} -> 使用默认值{default}", flush=True)
        return default


def load_mouse_codon_table(excel_path: str):
    """加载密码子表，增加路径校验和文件有效性检查，确保氨基酸为单字母"""
    print(f"📥 正在加载密码子表：{excel_path}", flush=True)

    # 1. 路径存在性校验
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"❌ 密码子表不存在！路径：{excel_path}")

    # 2. 文件大小校验（避免空文件）
    file_size = os.path.getsize(excel_path)
    if file_size < 1024:
        raise ValueError(f"❌ 密码子表文件过小（{file_size}字节），可能是空文件或损坏")

    # 3. 读取Excel文件（适配不同格式）
    file_ext = os.path.splitext(excel_path)[1].lower()
    try:
        if file_ext == ".xlsx":
            df = pd.read_excel(excel_path, engine="openpyxl")
        else:
            df = pd.read_excel(excel_path, engine="xlrd")
    except Exception as e:
        raise RuntimeError(f"❌ 读取密码子表失败：{str(e)}") from e

    print(f"📋 密码子表列名：{df.columns.tolist()}", flush=True)

    # 4. 必要列校验（根据Excel实际列名调整）
    col_map = {
        "codon": "condon",  # Excel中的密码子列名
        "amino_acid": "name",  # Excel中的氨基酸列名
        "cai": "CAI",  # Excel中的CAI列名
        "csi": "CSI",  # Excel中的CSI列名
        "tai": "TAI"  # Excel中的TAI列名
    }

    missing_cols = [col for col in col_map.values() if col not in df.columns]
    if missing_cols:
        raise ValueError(f"❌ Excel缺少必要列：{missing_cols}（需要{list(col_map.values())}）")

    # 5. 解析密码子数据（表格中氨基酸已为单字母，简化处理）
    valid_codon_count = 0
    for idx, row in df.iterrows():
        # 密码子格式校验（3个碱基，仅含ATCG）
        codon = str(row[col_map["codon"]]).upper().strip()
        if len(codon) != 3 or not all(base in "ATCG" for base in codon):
            print(f"⚠️  第{idx + 1}行：无效密码子{codon}，跳过", flush=True)
            continue

        # 氨基酸处理（直接使用单字母）
        amino_raw = str(row[col_map["amino_acid"]]).strip().upper()
        if amino_raw in "ACDEFGHIKLMNPQRSTVWY":
            amino = amino_raw
        elif amino_raw == "STOP":
            print(f"ℹ️  第{idx + 1}行：终止密码子{codon}，跳过", flush=True)
            continue
        else:
            print(f"⚠️  第{idx + 1}行：无效氨基酸{amino_raw}，跳过", flush=True)
            continue

        # 存储密码子-氨基酸映射
        MOUSE_CODON_WEIGHTS["codon2amino"][codon] = amino
        valid_codon_count += 1

        # 指标值解析（确保非负）
        cai_val = safe_convert_to_float(row[col_map["cai"]])
        csi_val = safe_convert_to_float(row[col_map["csi"]])
        tai_val = safe_convert_to_float(row[col_map["tai"]])

        MOUSE_CODON_WEIGHTS["cai_weights"][codon] = cai_val if cai_val >= 0 else 0.0
        MOUSE_CODON_WEIGHTS["csi_weights"][codon] = csi_val if csi_val >= 0 else 0.0
        MOUSE_CODON_WEIGHTS["tai_weights"][codon] = tai_val if tai_val >= 0 else 0.0

    print(f"✅ 密码子表加载完成：有效密码子数 {valid_codon_count} | 覆盖氨基酸：{set(MOUSE_CODON_WEIGHTS['codon2amino'].values())}", flush=True)


# 加载密码子表（启动时执行）
try:
    load_mouse_codon_table(excel_path=PATH_CONFIG["codon_table_path"])
except Exception as e:
    print(f"❌ 密码子表加载失败：{str(e)}", flush=True)
    sys.exit(1)


def calculate_cai(dna_seq: str) -> float:
    """计算密码子适应指数（CAI）"""
    valid_length = len(dna_seq) // 3 * 3
    if valid_length == 0:
        return np.nan
    codons = [dna_seq[i:i + 3] for i in range(0, valid_length, 3)]
    cai_values = [MOUSE_CODON_WEIGHTS["cai_weights"][codon] for codon in codons if
                  codon in MOUSE_CODON_WEIGHTS["cai_weights"]]
    if not cai_values:
        return np.nan
    # 避免log(0)错误
    cai_values = [v + 1e-6 for v in cai_values]
    return np.exp(np.mean(np.log(cai_values)))


def calculate_tai(dna_seq: str) -> float:
    """计算密码子翻译适应指数（TAI）"""
    valid_length = len(dna_seq) // 3 * 3
    if valid_length == 0:
        return np.nan
    codons = [dna_seq[i:i + 3] for i in range(0, valid_length, 3)]
    tai_values = [MOUSE_CODON_WEIGHTS["tai_weights"][codon] for codon in codons if
                  codon in MOUSE_CODON_WEIGHTS["tai_weights"]]
    if not tai_values:
        return np.nan
    tai_values = [v + 1e-6 for v in tai_values]
    return np.exp(np.mean(np.log(tai_values)))


def calculate_csi(dna_seq: str) -> float:
    """计算密码子使用相似性指数（CSI）"""
    valid_length = len(dna_seq) // 3 * 3
    if valid_length == 0:
        return np.nan
    codons = [dna_seq[i:i + 3] for i in range(0, valid_length, 3)]
    csi_values = [MOUSE_CODON_WEIGHTS["csi_weights"][codon] for codon in codons if
                  codon in MOUSE_CODON_WEIGHTS["csi_weights"]]
    if not csi_values:
        return np.nan
    csi_values = [v + 1e-6 for v in csi_values]
    return np.exp(np.mean(np.log(csi_values)))


def calculate_rcf(dna_seq: str) -> float:
    """计算稀有密码子频率（RCF）：1 - 稀有密码子占比"""
    from rl_config_enhanced_fixed import RARE_CODONS
    valid_length = len(dna_seq) // 3 * 3
    if valid_length == 0:
        return np.nan
    codons = [dna_seq[i:i + 3] for i in range(0, valid_length, 3)]
    total_codons = len(codons)
    if total_codons == 0:
        return np.nan
    rare_count = sum(1 for codon in codons if codon in RARE_CODONS)
    return 1 - (rare_count / total_codons)


def calculate_mfe(dna_seq: str) -> tuple[float, str]:
    """
    计算MFE（最小折叠自由能）：仅返回结果，不单独打印日志（统一在指标中展示）
    返回：(MFE值, 状态描述)，计算失败返回(np.nan, 错误信息)
    """
    # 1. 校验RNAfold路径有效性
    if not os.path.exists(MFE_CONFIG['rnafold_path']):
        return np.nan, "RNAfold路径不存在"

    # 2. 转换DNA为RNA（T→U）并清理无效字符
    rna_seq = dna_seq.strip().upper().replace('T', 'U')
    rna_seq = re.sub(r'[^ACGU]', '', rna_seq)  # 只保留RNA有效碱基（A/C/G/U）
    if len(rna_seq) < 10:
        return np.nan, "序列过短（<10碱基）"

    try:
        # 3. 调用RNAfold（Windows下必须开启shell=True）
        cmd = [MFE_CONFIG['rnafold_path'], "--noPS"]  # --noPS：关闭PostScript图形输出
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,  # 从标准输入传入RNA序列
            stdout=subprocess.PIPE,  # 捕获标准输出
            stderr=subprocess.PIPE,  # 捕获错误输出
            text=True,  # 文本模式
            shell=True,  # Windows环境必需
            encoding='utf-8',  # 明确编码
            creationflags=subprocess.CREATE_NO_WINDOW  # 隐藏命令行窗口
        )

        # 4. 传递RNA序列并等待结果（设置超时）
        stdout, stderr = process.communicate(input=rna_seq, timeout=MFE_CONFIG['timeout'])
        exit_code = process.wait()  # 获取进程退出码

        # 5. 检查RNAfold执行状态
        if exit_code != 0:
            return np.nan, f"执行失败（代码{exit_code}）"

        # 6. 解析MFE值
        lines = stdout.strip().split('\n')
        if len(lines) < 2:
            return np.nan, "输出格式异常"

        mfe_line = lines[-1]  # 最后一行包含MFE值
        mfe_match = re.search(r'\(\s*(-?\d+\.\d+)\s*\)', mfe_line)
        if not mfe_match:
            return np.nan, "未匹配到MFE值"

        # 7. 提取并返回MFE值
        mfe_value = float(mfe_match.group(1))
        return mfe_value, "计算成功"

    except subprocess.TimeoutExpired:
        process.kill()
        return np.nan, f"超时（{MFE_CONFIG['timeout']}秒）"
    except Exception as e:
        return np.nan, f"未知错误：{str(e)[:50]}"


# 指标函数映射（供外部调用）
METRIC_FUNCTIONS = {
    "CAI": calculate_cai,
    "CSI": calculate_csi,
    "TAI": calculate_tai,
    "RCF": calculate_rcf,
    "MFE": calculate_mfe
}

# 测试代码（启动时验证指标计算功能）
if __name__ == "__main__":
    print("==================================================", flush=True)
    print("📝 测试指标计算功能", flush=True)
    print("==================================================", flush=True)
    test_dna = "ATGGCCCTGTGGATGCGCCTGCTGCCGCTGCTGGCCCTGGCC"  # 测试DNA序列
    print(f"测试DNA序列：{test_dna}", flush=True)
    print(f"DNA长度：{len(test_dna)}碱基", flush=True)

    for metric_name, metric_func in METRIC_FUNCTIONS.items():
        print(f"\n{metric_name}计算：", flush=True)
        if metric_name == "MFE":
            val, status = metric_func(test_dna)
            print(f"  结果：{val:.4f} kcal/mol | 状态：{status}", flush=True)
        else:
            val = metric_func(test_dna)
            print(f"  结果：{val:.4f}", flush=True)