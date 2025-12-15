import torch
import numpy as np
import RNA
from typing import List, Tuple, Dict, Any
import random


class FinalMetricsCodonEnv:
    def __init__(self, amino_seq: str, codon_table: Dict[str, List[Dict]],
                 initial_codon_seq: str = None, max_codons_per_aa: int = 6):
        """
        基于最终指标的密码子优化环境

        参数:
            amino_seq: 氨基酸序列
            codon_table: 密码子表
            initial_codon_seq: 初始密码子序列
            max_codons_per_aa: 每个氨基酸的最大候选密码子数
        """
        self.amino_seq = amino_seq
        self.codon_table = codon_table
        self.amino_to_codons = {}
        self.codon_to_features = {}

        # 构建氨基酸到密码子的映射
        for codon_info in codon_table:
            aa = codon_info['name']
            codon = codon_info['condon']

            if aa not in self.amino_to_codons:
                self.amino_to_codons[aa] = []

            self.amino_to_codons[aa].append(codon)

            # 存储密码子特征
            self.codon_to_features[codon] = {
                'CSI': codon_info.get('CSI', 0),
                'tRNA': codon_info.get('tRNA', 0),
                'tRNAnum': codon_info.get('tRNAnum', 0),
                'TAI': codon_info.get('TAI', 0),
                'tRNAsum': codon_info.get('tRNAsum', 0),
                'gengnum': codon_info.get('gengnum', 0),
                'CAI': codon_info.get('CAI', 0)
            }

        # 最大候选密码子数
        self.max_codons_per_aa = max_codons_per_aa

        # 初始化状态
        if initial_codon_seq:
            self.current_codon_seq = initial_codon_seq
        else:
            self.current_codon_seq = self._initialize_random_codon_seq()

        self.original_codon_seq = self.current_codon_seq
        self.current_position = 0
        self.seq_len = len(amino_seq)

        # 氨基酸到索引的映射（用于编码）
        self.amino_vocab = sorted(set(self.amino_seq))
        self.amino_to_idx = {aa: idx for idx, aa in enumerate(self.amino_vocab)}

        # 计算参考序列的最终指标
        self.reference_metrics = self.calculate_final_metrics(amino_seq, self.original_codon_seq)

        print(f"✅ 环境初始化完成: {self.seq_len}个氨基酸")
        print(f"📊 参考序列: |MFE|={self.reference_metrics['MFE']:.1f}, GC={self.reference_metrics['GC']:.1f}%")

    def _initialize_random_codon_seq(self) -> str:
        """初始化随机密码子序列"""
        codon_seq = []
        for aa in self.amino_seq:
            if aa in self.amino_to_codons and self.amino_to_codons[aa]:
                codon = random.choice(self.amino_to_codons[aa])
                codon_seq.append(codon)
            else:
                # 如果没有找到密码子，使用默认
                print(f"⚠️  警告: 氨基酸 '{aa}' 没有找到对应的密码子")
                codon_seq.append('AAA')  # 默认密码子

        return ''.join(codon_seq)

    def get_codon_features(self, codon: str) -> np.ndarray:
        """获取密码子特征向量"""
        features = self.codon_to_features.get(codon, {})
        return np.array([
            features.get('CSI', 0),
            features.get('tRNA', 0),
            features.get('tRNAnum', 0),
            features.get('TAI', 0),
            features.get('tRNAsum', 0),
            features.get('gengnum', 0),
            features.get('CAI', 0),
            # 添加一些额外特征
            codon.count('G') + codon.count('C'),  # GC数
            len(codon),  # 密码子长度（应该是3）
            0.0  # 固定填充值，替代随机噪声
        ], dtype=np.float32)

    def calculate_final_metrics(self, amino_seq: str, codon_seq: str) -> Dict[str, float]:
        """计算最终指标"""
        # 计算MFE（最小自由能）
        mfe = self._calculate_mfe(codon_seq)

        # 计算GC含量
        gc_content = self._calculate_gc_content(codon_seq)

        # 计算CAI（密码子适应指数）
        cai = self._calculate_cai(codon_seq)

        # 计算TAI（tRNA适应指数）
        tai = self._calculate_tai(codon_seq)

        # 计算CSI（密码子稳定指数）
        csi = self._calculate_csi(codon_seq)

        # 计算tRNA相关指标
        trna_metrics = self._calculate_trna_metrics(codon_seq)

        return {
            'MFE': abs(mfe),  # 取绝对值，因为MFE是负数
            'GC': gc_content * 100,
            'CAI': cai,
            'TAI': tai,
            'CSI': csi,
            'tRNA': trna_metrics['tRNA'],
            'tRNAnum': trna_metrics['tRNAnum'],
            'tRNAsum': trna_metrics['tRNAsum'],
            'gengnum': trna_metrics['gengnum']
        }

    def _calculate_mfe(self, codon_seq: str) -> float:
        """计算最小自由能"""
        try:
            structure, mfe = RNA.fold(codon_seq)
            return mfe
        except Exception as e:
            print(f"⚠️  MFE计算错误: {e}")
            return -100.0  # 默认值

    def _calculate_gc_content(self, codon_seq: str) -> float:
        """计算GC含量"""
        if not codon_seq:
            return 0.5
        gc_count = codon_seq.count('G') + codon_seq.count('C')
        return gc_count / len(codon_seq)

    def _calculate_cai(self, codon_seq: str) -> float:
        """计算CAI"""
        try:
            total = 0
            count = 0
            for i in range(0, len(codon_seq), 3):
                codon = codon_seq[i:i + 3]
                if codon in self.codon_to_features:
                    cai_val = self.codon_to_features[codon].get('CAI', 0)
                    total += cai_val
                    count += 1

            return total / count if count > 0 else 0.5
        except Exception as e:
            print(f"⚠️  CAI计算错误: {e}")
            return 0.5

    def _calculate_tai(self, codon_seq: str) -> float:
        """计算TAI"""
        try:
            total = 0
            count = 0
            for i in range(0, len(codon_seq), 3):
                codon = codon_seq[i:i + 3]
                if codon in self.codon_to_features:
                    tai_val = self.codon_to_features[codon].get('TAI', 0)
                    total += tai_val
                    count += 1

            return total / count if count > 0 else 0.5
        except Exception as e:
            print(f"⚠️  TAI计算错误: {e}")
            return 0.5

    def _calculate_csi(self, codon_seq: str) -> float:
        """计算CSI"""
        try:
            total = 0
            count = 0
            for i in range(0, len(codon_seq), 3):
                codon = codon_seq[i:i + 3]
                if codon in self.codon_to_features:
                    csi_val = self.codon_to_features[codon].get('CSI', 0)
                    total += csi_val
                    count += 1

            return total / count if count > 0 else 0.5
        except Exception as e:
            print(f"⚠️  CSI计算错误: {e}")
            return 0.5

    def _calculate_trna_metrics(self, codon_seq: str) -> Dict[str, float]:
        """计算tRNA相关指标"""
        try:
            trna_total = 0
            trnanum_total = 0
            trnasum_total = 0
            gengnum_total = 0
            count = 0

            for i in range(0, len(codon_seq), 3):
                codon = codon_seq[i:i + 3]
                if codon in self.codon_to_features:
                    features = self.codon_to_features[codon]
                    trna_total += features.get('tRNA', 0)
                    trnanum_total += features.get('tRNAnum', 0)
                    trnasum_total += features.get('tRNAsum', 0)
                    gengnum_total += features.get('gengnum', 0)
                    count += 1

            if count == 0:
                return {'tRNA': 0.5, 'tRNAnum': 0.5, 'tRNAsum': 0.5, 'gengnum': 0.5}

            return {
                'tRNA': trna_total / count,
                'tRNAnum': trnanum_total / count,
                'tRNAsum': trnasum_total / count,
                'gengnum': gengnum_total / count
            }
        except Exception as e:
            print(f"⚠️  tRNA指标计算错误: {e}")
            return {'tRNA': 0.5, 'tRNAnum': 0.5, 'tRNAsum': 0.5, 'gengnum': 0.5}

    def get_state(self):
        """获取当前状态"""
        # 获取氨基酸序列的索引表示
        amino_idx_seq = [self.amino_to_idx[aa] for aa in self.amino_seq]

        # 计算当前序列的最终指标
        current_metrics = self.calculate_final_metrics(self.amino_seq, self.current_codon_seq)

        # 构建参考特征向量（9个指标）
        reference_features = np.array([
            current_metrics.get('MFE', 0),
            current_metrics.get('GC', 0),
            current_metrics.get('CAI', 0),
            current_metrics.get('TAI', 0),
            current_metrics.get('CSI', 0),
            current_metrics.get('tRNA', 0),
            current_metrics.get('tRNAnum', 0),
            current_metrics.get('tRNAsum', 0),
            current_metrics.get('gengnum', 0)
        ], dtype=np.float32)

        # 获取候选密码子信息
        candidate_codons_info = []
        for aa in self.amino_seq:
            codons = self.amino_to_codons.get(aa, [])
            codon_features = []

            # 获取每个密码子的特征
            for codon in codons[:self.max_codons_per_aa]:
                features = self.get_codon_features(codon)
                codon_features.append(features)

            # 如果该氨基酸的密码子数量不足，用零填充
            while len(codon_features) < self.max_codons_per_aa:
                codon_features.append(np.zeros(10, dtype=np.float32))

            candidate_codons_info.append(codon_features[:self.max_codons_per_aa])

        # 转换为张量并确保维度正确
        amino_tensor = torch.tensor(amino_idx_seq, dtype=torch.long).unsqueeze(0)  # [1, seq_len]
        ref_tensor = torch.tensor(reference_features, dtype=torch.float32).unsqueeze(0)  # [1, 9]
        codon_tensor = torch.tensor(candidate_codons_info, dtype=torch.float32).unsqueeze(
            0)  # [1, seq_len, max_codons, 10]

        # 验证维度
        assert amino_tensor.shape == (1, self.seq_len), f"氨基酸张量维度错误: {amino_tensor.shape}"
        assert ref_tensor.shape == (1, 9), f"参考特征张量维度错误: {ref_tensor.shape}"
        assert codon_tensor.shape == (1, self.seq_len, self.max_codons_per_aa,
                                      10), f"密码子张量维度错误: {codon_tensor.shape}"

        return (amino_tensor, ref_tensor, codon_tensor)

    def step(self, action: int) -> Tuple[Any, float, bool, Dict]:
        """
        执行一步动作

        参数:
            action: 选择的密码子索引

        返回:
            next_state: 下一个状态
            reward: 奖励值
            done: 是否结束
            info: 额外信息
        """
        if self.current_position >= self.seq_len:
            done = True
            return self.get_state(), 0.0, done, {}

        # 获取当前氨基酸
        current_aa = self.amino_seq[self.current_position]

        # 获取该氨基酸的候选密码子
        candidate_codons = self.amino_to_codons.get(current_aa, [])

        # 确保action在有效范围内
        action_idx = min(action, len(candidate_codons) - 1) if candidate_codons else 0
        selected_codon = candidate_codons[action_idx] if candidate_codons else 'AAA'

        # 更新当前密码子序列
        codon_list = list(self.current_codon_seq)
        start_pos = self.current_position * 3
        end_pos = start_pos + 3
        if end_pos <= len(codon_list):
            codon_list[start_pos:end_pos] = selected_codon
        else:
            codon_list.extend(selected_codon)
        self.current_codon_seq = ''.join(codon_list)

        # 移动到下一个位置
        self.current_position += 1

        # 检查是否完成
        done = self.current_position >= self.seq_len

        # 如果完成，计算奖励
        reward = self._calculate_reward() if done else 0.0

        next_state = self.get_state()
        info = {
            'position': self.current_position,
            'amino_acid': current_aa,
            'selected_codon': selected_codon,
            'done': done
        }

        return next_state, reward, done, info

    def _calculate_reward(self) -> float:
        """计算最终奖励"""
        try:
            # 计算当前序列的最终指标
            current_metrics = self.calculate_final_metrics(self.amino_seq, self.current_codon_seq)

            # 基础奖励：基于|MFE|的改进
            mfe_score = current_metrics['MFE']
            ref_mfe = self.reference_metrics['MFE']
            mfe_improvement = max(0, mfe_score - ref_mfe)

            reward = mfe_improvement / 10  # 基础奖励缩放

            # 目标达成奖励
            if mfe_score >= 700.0:
                reward += 100.0
            elif mfe_score >= 600.0:
                reward += 50.0

            # GC含量奖励（45%-65%之间）
            gc_content = current_metrics['GC']
            if 45 <= gc_content <= 65:
                reward += 10.0
            elif 40 <= gc_content <= 70:
                reward += 5.0
            else:
                reward -= 5.0

            # 其他指标奖励
            if current_metrics['CAI'] >= 0.8:
                reward += 10.0
            if current_metrics['TAI'] >= 0.7:
                reward += 5.0

            return reward
        except Exception as e:
            print(f"⚠️  奖励计算错误: {e}")
            return 0.0

    def reset(self) -> Any:
        """重置环境"""
        self.current_position = 0
        self.current_codon_seq = self._initialize_random_codon_seq()
        return self.get_state()

    def render(self):
        """显示当前状态"""
        print(f"位置: {self.current_position}/{self.seq_len}")
        current_aa = self.amino_seq[self.current_position] if self.current_position < self.seq_len else 'END'
        print(f"当前氨基酸: {current_aa}")
        print(f"当前密码子序列前100个字符: {self.current_codon_seq[:100]}")

        if self.current_position >= self.seq_len:
            metrics = self.calculate_final_metrics(self.amino_seq, self.current_codon_seq)
            print(f"最终指标: |MFE|={metrics['MFE']:.1f}, GC={metrics['GC']:.1f}%, CAI={metrics['CAI']:.3f}")