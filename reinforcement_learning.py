# -------------------------- 解决SSL证书问题 --------------------------
import os
import ssl

ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""

import torch
import numpy as np
import pandas as pd
import subprocess
import re
from datetime import datetime
from transformers import AutoTokenizer
from CodonEvaluation import METRIC_FUNCTIONS, MOUSE_CODON_WEIGHTS
from MUSfinetune import CodonMetricPredictor

# -------------------------- 核心配置 --------------------------
MODEL_PATH = r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\CodonTransformer\models\finetuned_4metrics.pth.ckpt"
TOKENIZER_PATH = "adibvafa/CodonTransformer"
TARGET_METRICS = {
    "CAI": 0.7,
    "CSI": 0.8,
    "TAI": 0.4,
    "RCF": 0.95
}
MFE_CONFIG = {
    'rnafold_path': r"D:\pzc\ViennaRNA\RNAfold.exe",
    'timeout': 300
}
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# -------------------------- MFE计算函数 --------------------------
def calculate_mfe_with_rnafold(sequence: str) -> tuple[float, str]:
    """使用ViennaRNA的RNAfold工具计算MFE"""
    rna_seq = sequence.strip().upper().replace('T', 'U')
    rna_seq = re.sub(r'[^ACGU]', '', rna_seq)

    if len(rna_seq) < 10:
        return np.nan, "序列过短（<10个碱基）"
    if not os.path.exists(MFE_CONFIG['rnafold_path']):
        return np.nan, f"RNAfold路径不存在：{MFE_CONFIG['rnafold_path']}"

    try:
        cmd = [MFE_CONFIG['rnafold_path'], "--noPS"]
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=True
        )
        stdout, stderr = process.communicate(input=rna_seq, timeout=MFE_CONFIG['timeout'])

        if process.returncode == 0 and stdout:
            mfe_match = re.search(r'\(\s*(-?\d+\.\d+)\s*\)', stdout)
            if mfe_match:
                return float(mfe_match.group(1)), "计算成功"
            else:
                return np.nan, "未匹配到MFE值"
        else:
            return np.nan, f"RNAfold执行失败：{stderr[:100]}"

    except subprocess.TimeoutExpired:
        process.kill()
        return np.nan, f"计算超时（超过{MFE_CONFIG['timeout']}秒）"
    except Exception as e:
        return np.nan, f"未知错误：{str(e)[:100]}"


# -------------------------- 优化序列生成器 --------------------------
class SequenceOptimizer:
    def __init__(self):
        # 加载Tokenizer和模型
        print("📥 加载模型组件...")

        # 1. 加载Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

        # 2. 初始化模型
        self.model = CodonMetricPredictor(num_metrics=4)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ 模型初始化完成，使用设备：{self.device}")

    def generate_optimized_sequence_simple(self, protein_seq):
        """生成优化序列（简化版本）"""
        # 氨基酸到密码子的映射
        amino_to_codons = {}
        for codon, amino in MOUSE_CODON_WEIGHTS["codon2amino"].items():
            if amino not in amino_to_codons:
                amino_to_codons[amino] = []
            amino_to_codons[amino].append(codon)

        # 生成初始序列（使用最常用的密码子）
        optimized_codons = []
        for amino in protein_seq.upper():
            if amino not in amino_to_codons:
                raise ValueError(f"❌ 未知氨基酸：{amino}")

            # 获取该氨基酸的所有密码子
            candidates = amino_to_codons[amino]

            # 优先选择CSI权重最高的密码子（最优化）
            best_codon = None
            best_csi = -1
            for codon in candidates:
                csi_weight = MOUSE_CODON_WEIGHTS["csi_weights"].get(codon, 0)
                if csi_weight > best_csi:
                    best_csi = csi_weight
                    best_codon = codon

            if best_codon:
                optimized_codons.append(best_codon)
            else:
                # 如果没有找到，使用第一个候选密码子
                optimized_codons.append(candidates[0])

        optimized_dna = "".join(optimized_codons)
        print(f"ℹ️  生成DNA序列长度：{len(optimized_dna)}个碱基")
        return optimized_dna

    def generate_random_optimized_sequence(self, protein_seq, num_variants=3):
        """生成随机优化的序列变体"""
        amino_to_codons = {}
        for codon, amino in MOUSE_CODON_WEIGHTS["codon2amino"].items():
            if amino not in amino_to_codons:
                amino_to_codons[amino] = []
            amino_to_codons[amino].append(codon)

        all_variants = []

        for variant_idx in range(num_variants):
            optimized_codons = []
            for amino in protein_seq.upper():
                if amino not in amino_to_codons:
                    raise ValueError(f"❌ 未知氨基酸：{amino}")

                candidates = amino_to_codons[amino]

                # 随机选择一个密码子，但倾向于选择权重高的
                weights = [MOUSE_CODON_WEIGHTS["csi_weights"].get(codon, 0.1) for codon in candidates]
                # 归一化权重
                weights = [w + 0.1 for w in weights]  # 确保所有都有正权重
                weights = np.array(weights) / sum(weights)

                chosen_codon = np.random.choice(candidates, p=weights)
                optimized_codons.append(chosen_codon)

            optimized_dna = "".join(optimized_codons)
            all_variants.append(optimized_dna)

            print(f" 变体 {variant_idx + 1}：{len(optimized_dna)}个碱基")

        return all_variants

    def evaluate_sequence(self, dna_seq):
        """评估DNA序列的指标"""
        metrics = {}

        # 使用传统函数计算前四个指标
        for metric_name in ["CAI", "CSI", "TAI", "RCF"]:
            if metric_name in METRIC_FUNCTIONS:
                metrics[metric_name] = METRIC_FUNCTIONS[metric_name](dna_seq)
            else:
                metrics[metric_name] = np.nan

        # 使用模型预测指标（作为对比）
        with torch.no_grad():
            try:
                model_preds = self.model.predict_metrics(dna_seq[:200])  # 只取前200个碱基预测
                metrics["CAI_pred"] = model_preds["CAI"]
                metrics["CSI_pred"] = model_preds["CSI"]
                metrics["TAI_pred"] = model_preds["TAI"]
                metrics["MFE_pred"] = model_preds["MFE"]
            except Exception as e:
                print(f"⚠️ 模型预测失败：{str(e)}")
                metrics["CAI_pred"] = metrics["CSI_pred"] = metrics["TAI_pred"] = metrics["MFE_pred"] = np.nan

        # 计算MFE
        mfe_value, mfe_status = calculate_mfe_with_rnafold(dna_seq)
        metrics["MFE"] = mfe_value
        metrics["MFE_status"] = mfe_status

        # 计算奖励分数（可选）
        reward = 0.0
        for metric, target in TARGET_METRICS.items():
            current = metrics.get(metric, 0)
            if metric == "RCF":
                if 0.8 <= current <= 0.95:
                    reward += 1.0
                else:
                    penalty = abs(current - 0.875) * 2
                    reward -= penalty
            else:
                if current >= target:
                    reward += 1.0
                else:
                    reward -= (target - current) * 1.5

        # 全达标额外奖励
        all_meet = (
                metrics.get("CAI", 0) >= 0.7 and
                metrics.get("CSI", 0) >= 0.7 and
                metrics.get("TAI", 0) >= 0.4 and
                0.8 <= metrics.get("RCF", 0) <= 0.95
        )
        if all_meet:
            reward += 2.0

        metrics["reward"] = reward
        metrics["all_metrics_met"] = all_meet

        return metrics

    def save_results_to_excel(self, protein_seq, dna_variants, metrics_list):
        """保存所有结果到Excel"""
        time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"sequence_optimization_results_{time_stamp}.xlsx"
        output_path = os.path.join(os.getcwd(), output_filename)

        # 准备数据行
        rows = []
        for i, (dna_seq, metrics) in enumerate(zip(dna_variants, metrics_list)):
            # 处理MFE显示值
            mfe_val = metrics.get("MFE", np.nan)
            mfe_display = f"{mfe_val:.4f}" if not np.isnan(mfe_val) else "未计算成功"

            row = {
                "变体编号": i + 1,
                "蛋白质序列": protein_seq,
                "DNA序列": dna_seq,
                "DNA长度": len(dna_seq),
                "CAI值": round(metrics.get("CAI", 0), 4),
                "CAI预测值": round(metrics.get("CAI_pred", 0), 4) if not np.isnan(
                    metrics.get("CAI_pred", np.nan)) else "N/A",
                "CAI是否达标": "是" if metrics.get("CAI", 0) >= 0.7 else "否",
                "CSI值": round(metrics.get("CSI", 0), 4),
                "CSI预测值": round(metrics.get("CSI_pred", 0), 4) if not np.isnan(
                    metrics.get("CSI_pred", np.nan)) else "N/A",
                "CSI是否达标": "是" if metrics.get("CSI", 0) >= 0.7 else "否",
                "TAI值": round(metrics.get("TAI", 0), 4),
                "TAI预测值": round(metrics.get("TAI_pred", 0), 4) if not np.isnan(
                    metrics.get("TAI_pred", np.nan)) else "N/A",
                "TAI是否达标": "是" if metrics.get("TAI", 0) >= 0.4 else "否",
                "RCF值": round(metrics.get("RCF", 0), 4),
                "RCF是否达标": "是" if 0.8 <= metrics.get("RCF", 0) <= 0.95 else "否",
                "MFE值(kcal/mol)": mfe_display,
                "MFE预测值": round(metrics.get("MFE_pred", 0), 4) if not np.isnan(
                    metrics.get("MFE_pred", np.nan)) else "N/A",
                "MFE计算状态": metrics.get("MFE_status", "N/A"),
                "奖励分数": round(metrics.get("reward", 0), 4),
                "所有指标达标": "是" if metrics.get("all_metrics_met", False) else "否",
                "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            rows.append(row)

        # 创建DataFrame并保存
        df = pd.DataFrame(rows)
        df.to_excel(output_path, index=False, engine="openpyxl")
        print(f"\n📊 所有结果已保存到：{output_path}")
        return output_path


# -------------------------- 主程序 --------------------------
if __name__ == "__main__":
    try:
        print("=" * 60)
        print("🧬 DNA序列优化与评估系统")
        print("=" * 60)

        # 初始化优化器
        optimizer = SequenceOptimizer()

        # 输入蛋白质序列
        protein = "MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENKCNGTDAKVKLIKQELDKYKNAVTELQLLMQSTPATGSGSAICSGVAVCKVLHLEGEVNKIKSALLSTNKAVVSLSNGVSVLTFKVLDLKNYIDKQLLPILNKQSCSISNIETVIEFQQKNNRLLEITREFSVNAGVTTPVSTYMLTNSELLSLINDMPITNDQKKLMSNNVQIVRQQSYSIMCIIKEEVLAYVVQLPLYGVIDTPCWKLHTSPLCTTNTKEGSNICLTRTDRGWYCDNAGSVSFFPQAETCKVQSNRVFCDTMNSRTLPSEVNLCNVDIFNPKYDCKIMTSKTDVSSSVITSLGAIVSCYGKTKCTASNKNRGIIKTFSNGCDYVSNKGVDTVSVGNTLYCVNKQEGKSLYVKGEPIINFYDPLVFPSDEFDASISQVNEKINQSLAFIRKSDELLHNVNAGKSTTNIMITTIIIVIIVILLSLIAVGLLLY"

        print(f"📋 蛋白质序列长度：{len(protein)}个氨基酸")

        # 选项1：生成简单优化序列
        print("\n1️⃣ 生成简单优化序列...")
        simple_dna = optimizer.generate_optimized_sequence_simple(protein)
        print(f"   DNA序列（前100碱基）：{simple_dna[:100]}...")

        # 评估简单优化序列
        print("\n2️⃣ 评估简单优化序列...")
        simple_metrics = optimizer.evaluate_sequence(simple_dna)

        # 选项2：生成多个随机优化变体
        print("\n3️⃣ 生成随机优化变体（3个）...")
        num_variants = 3
        variant_dnas = optimizer.generate_random_optimized_sequence(protein, num_variants)

        # 评估所有变体
        print(f"\n4️⃣ 评估所有{num_variants + 1}个序列...")
        all_dnas = [simple_dna] + variant_dnas
        all_metrics = [simple_metrics]

        for i, dna_seq in enumerate(variant_dnas, 1):
            print(f"   评估变体 {i}...")
            metrics = optimizer.evaluate_sequence(dna_seq)
            all_metrics.append(metrics)

        # 显示最佳结果
        print("\n" + "=" * 60)
        print("🏆 最佳结果汇总")
        print("=" * 60)

        best_idx = -1
        best_reward = -np.inf
        best_meet_all = False

        for i, metrics in enumerate(all_metrics):
            if metrics.get("all_metrics_met", False):
                best_meet_all = True
                best_idx = i
                break
            if metrics.get("reward", 0) > best_reward:
                best_reward = metrics.get("reward", 0)
                best_idx = i

        if best_idx >= 0:
            best_dna = all_dnas[best_idx]
            best_metrics = all_metrics[best_idx]

            variant_name = "简单" if best_idx == 0 else f"变体 {best_idx}"
            print(f"最佳序列（{variant_name}）")
            print(f"DNA长度：{len(best_dna)}个碱基")
            print(f"DNA预览：{best_dna[:100]}...")

            print(f"\n📊 指标结果：")
            for metric_name in ["CAI", "CSI", "TAI", "RCF"]:
                value = best_metrics.get(metric_name, 0)
                target = TARGET_METRICS.get(metric_name, 0)
                if metric_name == "RCF":
                    meet = "✅" if 0.8 <= value <= 0.95 else "❌"
                    print(f"   - {metric_name}: {value:.4f} (目标: 0.8-0.95) {meet}")
                else:
                    meet = "✅" if value >= target else "❌"
                    print(f"   - {metric_name}: {value:.4f} (目标: ≥{target}) {meet}")

            # 修复MFE显示问题
            mfe_val = best_metrics.get("MFE", np.nan)
            mfe_status = best_metrics.get("MFE_status", "N/A")
            if not np.isnan(mfe_val):
                mfe_display = f"{mfe_val:.4f}"
            else:
                mfe_display = "未计算成功"
            print(f"   - MFE: {mfe_display} kcal/mol ({mfe_status})")

            print(f"\n🎯 奖励分数: {best_metrics.get('reward', 0):.4f}")
            print(f"📋 所有指标达标: {'✅' if best_metrics.get('all_metrics_met', False) else '❌'}")

        # 保存所有结果到Excel
        print("\n5️⃣ 保存结果到Excel...")
        output_file = optimizer.save_results_to_excel(protein, all_dnas, all_metrics)

        print("\n" + "=" * 60)
        print("🎉 程序执行完成！")
        print(f"📁 结果文件: {output_file}")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 运行出错：{str(e)}")
        import traceback

        traceback.print_exc()