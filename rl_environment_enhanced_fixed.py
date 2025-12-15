import numpy as np
import subprocess
import tempfile
import os
from collections import defaultdict

from CodonEvaluation import calculate_cai, calculate_tai, calculate_csi, calculate_mfe
from CodonEvaluation import MOUSE_CODON_WEIGHTS
from rl_config_enhanced_fixed import METRIC_TARGETS, ENHANCED_REWARD_WEIGHTS, EXPLORATION_CONFIG


class CodonOptimizationEnvEnhanced:
    def __init__(self, protein_seq):
        print("📥 初始化增强环境（强制GC≥50%优化）...", flush=True)

        self.protein_seq = protein_seq.upper()
        self.protein_len = len(protein_seq)

        # 初始化序列状态
        self.generated_codons = []
        self.generated_dna = ""
        self.generated_amino = ""
        self.current_step = 0

        # 密码子权重
        self.codon_weights = MOUSE_CODON_WEIGHTS.copy()

        # 稀有密码子定义（严格限制）
        self.rare_codons = {
            'ATA': 'I', 'TTA': 'L', 'TTG': 'L', 'CTA': 'L',
            'AGA': 'R', 'AGG': 'R', 'GTA': 'V', 'CGA': 'R',
            'CGG': 'R', 'TCA': 'S', 'TCG': 'S'
        }

        # 构建氨基酸到密码子的映射，按GC含量排序
        self.amino_to_candidates = defaultdict(list)
        for amino in set(self.protein_seq):
            all_codons = [codon for codon, a in self.codon_weights["codon2amino"].items() if a == amino]
            # 过滤稀有密码子
            non_rare_codons = [codon for codon in all_codons if codon not in self.rare_codons]

            # 如果过滤后没有候选，保留原始候选
            if not non_rare_codons:
                non_rare_codons = all_codons

            # 按GC含量从高到低排序
            non_rare_codons.sort(key=lambda x: (x.count('G') + x.count('C')) / 3.0, reverse=True)
            self.amino_to_candidates[amino] = non_rare_codons

        # MFE缓存
        self.mfe_cache = {}
        self.last_mfe_calc_step = -20
        self.last_abs_mfe = 0.0

        print(f"✅ 环境初始化完成: {self.protein_len}个氨基酸", flush=True)
        print(
            f"🎯 硬性目标: GC≥{METRIC_TARGETS['GC_HARD_MIN'] * 100:.0f}% | 优化目标: GC≥{METRIC_TARGETS['GC_TARGET_MIN'] * 100:.0f}%",
            flush=True)
        print(f"🎯 |MFE|≥{METRIC_TARGETS['MFE_ABS_MIN']} | TAI≥{METRIC_TARGETS['TAI_MIN']} | 稀有密码子=0", flush=True)

    def reset(self):
        """重置环境"""
        self.generated_codons = []
        self.generated_dna = ""
        self.generated_amino = ""
        self.current_step = 0
        self.mfe_cache.clear()
        self.last_mfe_calc_step = -20
        self.last_abs_mfe = 0.0

        return self._get_state()

    def _get_state(self):
        """获取当前状态"""
        current_metrics = self._calculate_metrics()

        return {
            "generated_dna": self.generated_dna,
            "generated_amino": self.generated_amino,
            "generated_codons": self.generated_codons,
            "current_amino": self.protein_seq[self.current_step] if self.current_step < self.protein_len else "",
            "current_metrics": current_metrics,
            "current_step": self.current_step,
            "remaining_amino": self.protein_len - self.current_step,
            "rare_ratio": self.get_rare_codon_ratio(),
            "gc_content": self.get_gc_content(),
            "codon_to_amino": self.codon_weights["codon2amino"]
        }

    def step(self, action):
        """执行一步动作"""
        if self.current_step >= self.protein_len:
            return self._get_state(), 0.0, True, {"status": "complete"}

        target_amino = self.protein_seq[self.current_step]

        # 校验动作有效性
        valid_actions = self.amino_to_candidates.get(target_amino, [])
        if action not in valid_actions:
            reward = ENHANCED_REWARD_WEIGHTS["invalid_action_penalty"]
            return self._get_state(), reward, False, {"status": "invalid"}

        # 保存上一步指标
        prev_metrics = self._calculate_metrics()
        prev_mfe_abs = abs(prev_metrics["MFE"]) if not np.isnan(prev_metrics["MFE"]) else 0.0
        prev_gc_content = self.get_gc_content()

        # 更新序列
        self.generated_codons.append(action)
        self.generated_dna += action
        self.generated_amino += target_amino
        self.current_step += 1

        # 计算当前指标
        current_metrics = self._calculate_metrics()

        # 计算奖励（强制GC≥50%）
        reward = self._calculate_gc_hard_constrained_reward(prev_metrics, current_metrics, action, prev_mfe_abs,
                                                            prev_gc_content)

        # 检查是否完成
        done = self.current_step >= self.protein_len

        # 定期显示进度
        if self.current_step % 100 == 0 or done:
            self._display_progress(current_metrics)

        return self._get_state(), reward, done, {
            "current_step": self.current_step,
            "target_amino": target_amino,
            "chosen_codon": action
        }

    def _calculate_gc_hard_constrained_reward(self, prev_metrics, current_metrics, chosen_codon, prev_mfe_abs,
                                              prev_gc_content):
        """强制GC约束的奖励计算"""
        reward = ENHANCED_REWARD_WEIGHTS["step_reward"]

        # 计算当前MFE绝对值和GC含量
        curr_mfe_abs = abs(current_metrics["MFE"]) if not np.isnan(current_metrics["MFE"]) else 0.0
        curr_gc_content = self.get_gc_content()

        # 1. 硬性GC约束（最高优先级）
        if curr_gc_content < METRIC_TARGETS["GC_HARD_MIN"]:
            # GC低于50%，严重惩罚
            gc_deficit = METRIC_TARGETS["GC_HARD_MIN"] - curr_gc_content
            reward += ENHANCED_REWARD_WEIGHTS["gc_below_hard_min"] * gc_deficit * 100
        elif curr_gc_content < METRIC_TARGETS["GC_TARGET_MIN"]:
            # GC在50%-55%之间，轻微惩罚
            gc_deficit = METRIC_TARGETS["GC_TARGET_MIN"] - curr_gc_content
            reward += ENHANCED_REWARD_WEIGHTS["gc_low_penalty"] * gc_deficit * 50
        else:
            # GC达到或超过55%，奖励
            gc_surplus = curr_gc_content - METRIC_TARGETS["GC_TARGET_MIN"]
            reward += ENHANCED_REWARD_WEIGHTS["gc_increment"] * gc_surplus * 100

        # GC改进奖励
        gc_improvement = curr_gc_content - prev_gc_content
        if gc_improvement > 0.001:
            reward += gc_improvement * ENHANCED_REWARD_WEIGHTS["gc_increment"] * 200

        # 2. MFE改进奖励（第二优先级，但仅在GC达标后有效）
        if not np.isnan(prev_metrics["MFE"]) and not np.isnan(current_metrics["MFE"]):
            mfe_improvement = curr_mfe_abs - prev_mfe_abs

            if mfe_improvement > 0:
                # |MFE|每增加10单位给奖励
                reward += ENHANCED_REWARD_WEIGHTS["mfe_increment"] * (mfe_improvement / 10.0)
            elif mfe_improvement < -5:  # 较大下降才惩罚
                reward += ENHANCED_REWARD_WEIGHTS["mfe_decrease_penalty"] * abs(mfe_improvement) / 10.0

        # 3. TAI阈值惩罚（非常轻微的惩罚）
        if current_metrics["TAI"] < METRIC_TARGETS["TAI_MIN"]:
            tai_deficit = METRIC_TARGETS["TAI_MIN"] - current_metrics["TAI"]
            # 只有当TAI非常低时才惩罚
            if tai_deficit > 0.2:
                reward -= tai_deficit * EXPLORATION_CONFIG["tai_penalty_factor"] * 2

        # 4. CAI和CSI改进奖励（较低权重）
        cai_improvement = current_metrics["CAI"] - prev_metrics["CAI"]
        if cai_improvement > 0.001:
            reward += ENHANCED_REWARD_WEIGHTS["cai_increment"] * cai_improvement * 50

        csi_improvement = current_metrics["CSI"] - prev_metrics["CSI"]
        if csi_improvement > 0.001:
            reward += ENHANCED_REWARD_WEIGHTS["csi_increment"] * csi_improvement * 50

        # 5. 稀有密码子惩罚（严格禁止）
        if chosen_codon in self.rare_codons:
            reward += ENHANCED_REWARD_WEIGHTS["rare_codon_penalty"] * EXPLORATION_CONFIG["rare_codon_penalty_factor"]

        # 6. 密码子GC偏好（强烈鼓励高GC密码子）
        codon_gc = (chosen_codon.count('G') + chosen_codon.count('C')) / 3.0
        if codon_gc >= 2 / 3:  # GC≥66.7%
            reward += 2.0
        elif codon_gc >= 0.5:  # GC≥50%
            reward += 0.5

        return reward

    def _calculate_final_reward(self, metrics):
        """计算最终奖励 - GC硬性约束"""
        reward = ENHANCED_REWARD_WEIGHTS["completion_bonus"]
        mfe_abs = abs(metrics["MFE"]) if not np.isnan(metrics["MFE"]) else 0.0
        gc_content = self.get_gc_content()
        rare_count = self.get_rare_codon_count()

        # GC含量奖励（硬性约束）
        if gc_content >= 0.50:
            reward += ENHANCED_REWARD_WEIGHTS["gc_stage_50"]
        if gc_content >= 0.55:
            reward += ENHANCED_REWARD_WEIGHTS["gc_stage_55"]
        if gc_content >= 0.60:
            reward += ENHANCED_REWARD_WEIGHTS["gc_stage_60"]
        if gc_content >= 0.65:
            reward += ENHANCED_REWARD_WEIGHTS["gc_stage_65"]

        # GC达标奖励
        if gc_content >= METRIC_TARGETS["GC_TARGET_MIN"]:
            reward += ENHANCED_REWARD_WEIGHTS["gc_target_bonus"]

        # MFE阶段性奖励
        if mfe_abs >= 300:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_stage_300"]
        if mfe_abs >= 400:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_stage_400"]
        if mfe_abs >= 500:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_stage_500"]
        if mfe_abs >= 600:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_stage_600"]
        if mfe_abs >= 700:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_stage_700"]
        if mfe_abs >= 800:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_stage_800"]

        # MFE目标奖励
        if mfe_abs >= METRIC_TARGETS["MFE_ABS_MIN"]:
            reward += ENHANCED_REWARD_WEIGHTS["mfe_target_bonus"]

        # 稀有密码子惩罚
        if rare_count > 0:
            reward += ENHANCED_REWARD_WEIGHTS["rare_codon_penalty"] * rare_count * 5

        # 全指标达标额外奖励（要求GC≥55%）
        if (metrics["CAI"] >= METRIC_TARGETS["CAI_MIN"] and
                metrics["TAI"] >= METRIC_TARGETS["TAI_MIN"] and
                metrics["CSI"] >= METRIC_TARGETS["CSI_MIN"] and
                mfe_abs >= METRIC_TARGETS["MFE_ABS_MIN"] and
                rare_count == 0 and
                gc_content >= METRIC_TARGETS["GC_TARGET_MIN"]):
            reward += ENHANCED_REWARD_WEIGHTS["all_targets_bonus"]

        return reward

    def _calculate_metrics(self):
        """计算当前指标"""
        if len(self.generated_codons) == 0:
            return {"CAI": 0.0, "TAI": 0.0, "CSI": 0.0, "MFE": np.nan}

        dna_seq = "".join(self.generated_codons)

        # MFE计算频率控制
        current_step = len(self.generated_codons)
        should_calc_mfe = (
                current_step % 50 == 0 or
                current_step == self.protein_len or
                current_step - self.last_mfe_calc_step >= 50
        )

        if should_calc_mfe:
            mfe, _ = self._calculate_mfe_batch(dna_seq)
            self.last_mfe_calc_step = current_step
        else:
            mfe = np.nan

        return {
            "CAI": calculate_cai(dna_seq),
            "TAI": calculate_tai(dna_seq),
            "CSI": calculate_csi(dna_seq),
            "MFE": mfe
        }

    def _calculate_mfe_batch(self, dna_seq):
        """批量计算MFE"""
        if dna_seq in self.mfe_cache:
            return self.mfe_cache[dna_seq], "cached"

        try:
            mfe, status = calculate_mfe(dna_seq)
            self.mfe_cache[dna_seq] = mfe
            return mfe, status
        except:
            return np.nan, "error"

    def _display_progress(self, metrics):
        """显示进度"""
        mfe_abs = abs(metrics["MFE"]) if not np.isnan(metrics["MFE"]) else 0.0
        gc_content = self.get_gc_content()
        rare_count = self.get_rare_codon_count()

        print(f"📊 进度{len(self.generated_codons)}/{self.protein_len}: "
              f"GC={gc_content:.1%} |MFE|={mfe_abs:.1f} TAI={metrics['TAI']:.4f} "
              f"CAI={metrics['CAI']:.4f} 稀有={rare_count}", flush=True)

    def get_candidate_codons(self, amino=None):
        """获取候选密码子（按GC含量排序）"""
        if amino is None:
            if self.current_step >= self.protein_len:
                return []
            amino = self.protein_seq[self.current_step]

        candidates = self.amino_to_candidates.get(amino, [])

        # 如果没有候选，返回所有可能的密码子并按GC排序
        if not candidates:
            candidates = [codon for codon, a in self.codon_weights["codon2amino"].items() if a == amino]
            candidates.sort(key=lambda x: (x.count('G') + x.count('C')) / 3.0, reverse=True)

        return candidates

    def get_rare_codon_count(self):
        """计算稀有密码子数量"""
        if not self.generated_codons:
            return 0
        return sum(1 for codon in self.generated_codons if codon in self.rare_codons)

    def get_rare_codon_ratio(self):
        """计算稀有密码子比例"""
        if not self.generated_codons:
            return 0.0
        rare_count = self.get_rare_codon_count()
        return rare_count / len(self.generated_codons)

    def get_gc_content(self):
        """计算GC含量"""
        if not self.generated_dna:
            return 0.0
        gc_count = self.generated_dna.count('G') + self.generated_dna.count('C')
        return gc_count / len(self.generated_dna)