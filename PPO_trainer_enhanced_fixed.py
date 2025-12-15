import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

from policy_network_enhanced_fixed import EnhancedPolicyNetwork
from rl_environment_enhanced_fixed import CodonOptimizationEnvEnhanced
from rl_config_enhanced_fixed import (
    METRIC_TARGETS, RL_HYPERPARAMS, ENHANCED_REWARD_WEIGHTS,
    EXPLORATION_CONFIG, PATH_CONFIG, REFERENCE_SEQUENCE
)


class PPOEnhancedTrainer:
    def __init__(self, protein_seq):
        print("🚀 初始化增强版PPO训练器（强制GC≥50%优化）", flush=True)

        self.protein_seq = protein_seq.upper()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 使用设备: {self.device}", flush=True)

        # 生成时间戳
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"enhanced_gc_hard_constrained_{self.timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)

        # 初始化环境
        self.env = CodonOptimizationEnvEnhanced(protein_seq)

        # 增强的策略网络
        self.policy_net = EnhancedPolicyNetwork(num_amino_acids=20).to(self.device)

        # 优化器和调度器
        self.optimizer = optim.AdamW(
            self.policy_net.parameters(),
            lr=RL_HYPERPARAMS["learning_rate"],
            weight_decay=1e-5,
            betas=(0.9, 0.999)
        )

        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=20,
            T_mult=2,
            eta_min=1e-6
        )

        # 训练参数
        self.batch_size = RL_HYPERPARAMS["batch_size"]
        self.epochs = RL_HYPERPARAMS["epochs"]
        self.gamma = RL_HYPERPARAMS["gamma"]
        self.gae_lambda = RL_HYPERPARAMS["gae_lambda"]
        self.clip_epsilon = RL_HYPERPARAMS["clip_epsilon"]
        self.entropy_coef = RL_HYPERPARAMS["entropy_coef"]
        self.value_coef = RL_HYPERPARAMS["value_coef"]
        self.max_grad_norm = RL_HYPERPARAMS["max_grad_norm"]

        # 训练日志
        self.train_log = {
            "epoch": [], "avg_reward": [], "avg_cai": [], "avg_tai": [],
            "avg_csi": [], "avg_mfe_abs": [], "best_mfe": [], "meet_target_rate": [],
            "total_loss": [], "policy_loss": [], "value_loss": [], "entropy_loss": [],
            "exploration_rate": [], "rare_codon_count": [], "gc_content": [],
            "mfe_improvement": [], "avg_gc": [], "best_gc": [], "gc_improvement": []
        }

        # 最佳序列记录
        self.best_sequences = {
            "best_mfe": {"mfe_abs": 0.0, "seq": "", "epoch": 0, "metrics": {}},
            "best_gc": {"gc_content": 0.0, "seq": "", "epoch": 0, "metrics": {}},
            "best_gc_mfe": {"mfe_abs": 0.0, "seq": "", "epoch": 0, "metrics": {}, "gc_content": 0.0},
            "best_reward": {"reward": -np.inf, "seq": "", "epoch": 0, "metrics": {}},
            "best_balanced": {"score": 0.0, "seq": "", "epoch": 0, "metrics": {}},
            "best_hard_gc": {"gc_content": 0.0, "seq": "", "epoch": 0, "metrics": {}}  # 新增：硬性GC达标序列
        }

        # 参考序列信息
        self.reference_seq = REFERENCE_SEQUENCE
        ref_gc = self._calculate_gc(self.reference_seq['dna'])
        print(
            f"📊 参考序列: GC={ref_gc:.1%}, |MFE|={abs(self.reference_seq['mfe']):.1f}, TAI={self.reference_seq['tai']:.4f}",
            flush=True)

        print("✅ 训练器初始化完成", flush=True)

    def _calculate_gc(self, dna_seq):
        """计算GC含量（静态方法）"""
        if not dna_seq:
            return 0.0
        gc_count = dna_seq.count('G') + dna_seq.count('C')
        return gc_count / len(dna_seq)

    def _compute_gae(self, rewards, values, dones, next_value):
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value_t = next_value
            else:
                next_value_t = values[t + 1]

            delta = rewards[t] + self.gamma * next_value_t * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

        return advantages, returns

    def _select_action(self, state, epoch, step):
        """智能动作选择 - 强制GC偏好"""
        current_amino = state["current_amino"]
        candidate_codons = self.env.get_candidate_codons(current_amino)

        if not candidate_codons:
            return "AAA", 1.0, 0.0

        # 动态探索率（大幅增加）
        exploration_rate = self._get_exploration_rate(epoch, step)

        # 获取当前GC含量
        current_gc = state.get("gc_content", 0.0)

        try:
            # 使用策略网络计算概率
            action_probs, state_value = self.policy_net.get_action_prob(
                state, candidate_codons, self.env.codon_weights, requires_grad=False
            )

            # 确保action_probs是有效的概率分布
            if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
                print(f"⚠️  无效的概率分布，使用均匀分布", flush=True)
                action_probs = torch.ones(len(candidate_codons), device=self.device) / len(candidate_codons)
                state_value = torch.tensor(0.0, device=self.device)

        except Exception as e:
            print(f"❌ 策略网络计算失败: {str(e)}", flush=True)
            # 使用均匀分布作为后备
            action_probs = torch.ones(len(candidate_codons), device=self.device) / len(candidate_codons)
            state_value = torch.tensor(0.0, device=self.device)

        # 探索策略：强烈偏好高GC密码子
        if np.random.random() < exploration_rate:
            # 探索阶段：超强GC偏置
            gc_scores = []
            for codon in candidate_codons:
                gc_content = (codon.count('G') + codon.count('C')) / 3.0
                tai = self.env.codon_weights["tai_weights"].get(codon, 0.0)
                cai = self.env.codon_weights["cai_weights"].get(codon, 0.0)

                # 如果当前GC低于50%，强制选择高GC密码子
                if current_gc < 0.50:
                    score = gc_content * 10.0 + tai * 0.05 + cai * 0.05 + np.random.random() * 0.1
                elif current_gc < 0.55:
                    score = gc_content * 5.0 + tai * 0.1 + cai * 0.1 + np.random.random() * 0.2
                else:
                    score = gc_content * 3.0 + tai * 0.2 + cai * 0.2 + np.random.random() * 0.3

                gc_scores.append((codon, score))

            gc_scores.sort(key=lambda x: x[1], reverse=True)

            # 探索范围：根据GC含量动态调整
            if current_gc < 0.50:
                explore_range = 1  # GC很低时只选最好的
            elif current_gc < 0.55:
                explore_range = min(3, len(gc_scores))
            else:
                explore_range = min(5, len(gc_scores))

            if explore_range > 0:
                explore_idx = np.random.randint(0, explore_range)
                action = gc_scores[explore_idx][0]
                prob = 0.1 + np.random.random() * 0.3
            else:
                action = candidate_codons[0]
                prob = 0.3

        else:
            # 利用阶段：按策略网络选择，但增加GC偏置
            probs_np = action_probs.cpu().numpy()

            # 确保概率有效
            if np.any(np.isnan(probs_np)) or np.any(np.isinf(probs_np)):
                probs_np = np.ones(len(candidate_codons)) / len(candidate_codons)

            # 根据当前GC含量调整探索：GC越低，GC偏置越大
            if current_gc < 0.50:
                gc_bias = np.array([(codon.count('G') + codon.count('C')) / 3.0 * 0.8 for codon in candidate_codons])
                noise = np.random.random(len(probs_np)) * 0.1
            elif current_gc < 0.55:
                gc_bias = np.array([(codon.count('G') + codon.count('C')) / 3.0 * 0.5 for codon in candidate_codons])
                noise = np.random.random(len(probs_np)) * 0.2
            else:
                gc_bias = np.array([(codon.count('G') + codon.count('C')) / 3.0 * 0.3 for codon in candidate_codons])
                noise = np.random.random(len(probs_np)) * 0.3

            noisy_probs = probs_np + noise + gc_bias
            noisy_probs = np.maximum(noisy_probs, 0)
            noisy_probs = noisy_probs / np.sum(noisy_probs)

            action_idx = np.random.choice(len(candidate_codons), p=noisy_probs)
            action = candidate_codons[action_idx]
            prob = probs_np[action_idx]

        return action, prob, state_value.item()

    def _get_exploration_rate(self, epoch, step):
        """动态探索率 - 早期大幅增加探索"""
        progress = epoch / self.epochs

        if epoch < EXPLORATION_CONFIG["mfe_focus_epoch"]:
            base_rate = EXPLORATION_CONFIG["initial_exploration"]
            decay = EXPLORATION_CONFIG["exploration_decay"] ** (epoch * 0.3)  # 大幅减缓衰减
        else:
            base_rate = EXPLORATION_CONFIG["initial_exploration"] * 0.8
            decay = EXPLORATION_CONFIG["exploration_decay"] ** (epoch * 0.8)

        # 序列生成后期降低探索率
        step_decay = max(0.8, 1.0 - (step / self.env.protein_len) * 0.2)

        return max(EXPLORATION_CONFIG["final_exploration"], base_rate * decay * step_decay)

    def _collect_trajectories(self, epoch):
        print(f"\n📥 收集第{epoch}轮轨迹（批次大小：{self.batch_size}）", flush=True)

        trajectories = []
        epoch_metrics = {
            "rewards": [], "cai": [], "tai": [], "csi": [], "mfe_abs": [],
            "rare_counts": [], "gc_contents": [], "meet_target": [],
            "mfe_improvements": [], "gc_improvements": []
        }

        current_sequences = []

        for batch_idx in range(self.batch_size):
            print(f"\n📌 批次{batch_idx + 1}/{self.batch_size}...", flush=True)

            state = self.env.reset()
            trajectory = {
                "states": [], "actions": [], "action_probs": [],
                "values": [], "rewards": [], "dones": []
            }

            done = False
            step_count = 0
            last_mfe_abs = 0.0
            last_gc = 0.0
            total_mfe_improvement = 0.0
            total_gc_improvement = 0.0

            with tqdm(total=self.env.protein_len, desc=f"序列生成", leave=False) as pbar:
                while not done:
                    action, prob, value = self._select_action(state, epoch, step_count)

                    # 执行动作
                    next_state, reward, done, info = self.env.step(action)

                    # 计算MFE改进
                    current_mfe_abs = abs(state["current_metrics"].get("MFE", 0)) if not np.isnan(
                        state["current_metrics"].get("MFE", 0)) else 0.0
                    if current_mfe_abs > last_mfe_abs:
                        total_mfe_improvement += (current_mfe_abs - last_mfe_abs)
                    last_mfe_abs = current_mfe_abs

                    # 计算GC改进
                    current_gc = state.get("gc_content", 0.0)
                    if current_gc > last_gc:
                        total_gc_improvement += (current_gc - last_gc)
                    last_gc = current_gc

                    # 记录轨迹
                    trajectory["states"].append(state)
                    trajectory["actions"].append(action)
                    trajectory["action_probs"].append(float(prob))
                    trajectory["values"].append(float(value))
                    trajectory["rewards"].append(float(reward))
                    trajectory["dones"].append(bool(done))

                    state = next_state
                    step_count += 1
                    pbar.update(1)

            # 序列完成，计算最终指标
            final_metrics = self.env._calculate_metrics()

            # 计算总奖励（包括最终奖励）
            total_reward = sum(trajectory["rewards"])
            final_reward = self.env._calculate_final_reward(final_metrics)
            total_reward += final_reward

            mfe_abs = abs(final_metrics["MFE"]) if not np.isnan(final_metrics["MFE"]) else 0.0
            gc_content = self.env.get_gc_content()
            rare_count = self.env.get_rare_codon_count()

            # 存储序列信息
            seq_info = {
                "epoch": epoch,
                "batch": batch_idx + 1,
                "sequence": self.env.generated_dna,
                "cai": float(final_metrics["CAI"]),
                "tai": float(final_metrics["TAI"]),
                "csi": float(final_metrics["CSI"]),
                "mfe": float(final_metrics["MFE"]) if not np.isnan(final_metrics["MFE"]) else 0.0,
                "mfe_abs": float(mfe_abs),
                "reward": float(total_reward),
                "rare_count": int(rare_count),
                "gc_content": float(gc_content),
                "mfe_improvement": float(total_mfe_improvement),
                "gc_improvement": float(total_gc_improvement)
            }

            self._update_best_sequences(seq_info, epoch)
            current_sequences.append(seq_info)

            # 收集指标
            epoch_metrics["rewards"].append(total_reward)
            epoch_metrics["cai"].append(seq_info["cai"])
            epoch_metrics["tai"].append(seq_info["tai"])
            epoch_metrics["csi"].append(seq_info["csi"])
            epoch_metrics["mfe_abs"].append(seq_info["mfe_abs"])
            epoch_metrics["rare_counts"].append(seq_info["rare_count"])
            epoch_metrics["gc_contents"].append(seq_info["gc_content"])
            epoch_metrics["mfe_improvements"].append(seq_info["mfe_improvement"])
            epoch_metrics["gc_improvements"].append(seq_info["gc_improvement"])

            # 检查是否达标
            meet_target = (
                    seq_info["cai"] >= METRIC_TARGETS["CAI_MIN"] and
                    seq_info["tai"] >= METRIC_TARGETS["TAI_MIN"] and
                    seq_info["csi"] >= METRIC_TARGETS["CSI_MIN"] and
                    seq_info["mfe_abs"] >= METRIC_TARGETS["MFE_ABS_MIN"] and
                    seq_info["rare_count"] <= METRIC_TARGETS["MAX_RARE_CODONS"] and
                    seq_info["gc_content"] >= METRIC_TARGETS["GC_TARGET_MIN"]
            )
            epoch_metrics["meet_target"].append(meet_target)

            # 计算GAE
            next_val = 0.0
            advantages, returns = self._compute_gae(
                trajectory["rewards"], trajectory["values"],
                trajectory["dones"], next_val
            )
            trajectory["advantages"] = advantages.tolist()
            trajectory["returns"] = returns.tolist()
            trajectories.append(trajectory)

            print(f"✅ 批次完成: GC={gc_content:.1%} |MFE|={mfe_abs:.1f} TAI={seq_info['tai']:.4f} "
                  f"稀有={rare_count} 奖励={total_reward:.1f}", flush=True)

        # 保存本轮序列
        self._save_epoch_sequences(epoch, current_sequences)

        # 计算平均指标
        avg_metrics = {
            "avg_reward": float(np.mean(epoch_metrics["rewards"])) if epoch_metrics["rewards"] else 0.0,
            "avg_cai": float(np.mean(epoch_metrics["cai"])) if epoch_metrics["cai"] else 0.0,
            "avg_tai": float(np.mean(epoch_metrics["tai"])) if epoch_metrics["tai"] else 0.0,
            "avg_csi": float(np.mean(epoch_metrics["csi"])) if epoch_metrics["csi"] else 0.0,
            "avg_mfe_abs": float(np.mean(epoch_metrics["mfe_abs"])) if epoch_metrics["mfe_abs"] else 0.0,
            "avg_rare_count": float(np.mean(epoch_metrics["rare_counts"])) if epoch_metrics["rare_counts"] else 0.0,
            "avg_gc_content": float(np.mean(epoch_metrics["gc_contents"])) if epoch_metrics["gc_contents"] else 0.0,
            "avg_mfe_improvement": float(np.mean(epoch_metrics["mfe_improvements"])) if epoch_metrics[
                "mfe_improvements"] else 0.0,
            "avg_gc_improvement": float(np.mean(epoch_metrics["gc_improvements"])) if epoch_metrics[
                "gc_improvements"] else 0.0,
            "meet_target_rate": float(np.mean(epoch_metrics["meet_target"])) if epoch_metrics["meet_target"] else 0.0,
            "best_mfe": float(max(epoch_metrics["mfe_abs"])) if epoch_metrics["mfe_abs"] else 0.0,
            "best_gc": float(max(epoch_metrics["gc_contents"])) if epoch_metrics["gc_contents"] else 0.0,
        }

        # 计算高GC最佳|MFE|（GC≥50%）
        gc_mfe_values = [m for m, g in zip(epoch_metrics["mfe_abs"], epoch_metrics["gc_contents"]) if g >= 0.50]
        if gc_mfe_values:
            avg_metrics["best_gc_mfe"] = float(max(gc_mfe_values))
        else:
            avg_metrics["best_gc_mfe"] = 0.0

        # 计算探索率
        exploration_rate = self._get_exploration_rate(epoch, 0)

        print(f"\n📊 第{epoch}轮统计:", flush=True)
        print(f"   平均指标: GC={avg_metrics['avg_gc_content']:.1%} |MFE|={avg_metrics['avg_mfe_abs']:.1f} "
              f"TAI={avg_metrics['avg_tai']:.4f}", flush=True)
        print(f"   最佳|MFE|: {avg_metrics['best_mfe']:.1f}, 最佳GC: {avg_metrics['best_gc']:.1%}", flush=True)
        print(f"   高GC(≥50%)最佳|MFE|: {avg_metrics['best_gc_mfe']:.1f}", flush=True)
        print(f"   MFE改进: {avg_metrics['avg_mfe_improvement']:.1f}, GC改进: {avg_metrics['avg_gc_improvement']:.3f}",
              flush=True)
        print(f"   稀有密码子: {avg_metrics['avg_rare_count']:.1f}, 达标率: {avg_metrics['meet_target_rate']:.1%}",
              flush=True)
        print(f"   探索率: {exploration_rate:.1%}, 有效轨迹: {len(trajectories)}/{self.batch_size}", flush=True)

        return trajectories, avg_metrics, exploration_rate

    def _update_policy(self, trajectories):
        """策略更新"""
        if not trajectories:
            print("⚠️  无有效轨迹，跳过策略更新", flush=True)
            return {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy_loss": 0.0}

        print(f"\n🔧 策略更新（{len(trajectories)}条轨迹）", flush=True)

        # 收集所有数据
        all_data = []
        for traj in trajectories:
            for i in range(len(traj["states"])):
                all_data.append({
                    "state": traj["states"][i],
                    "action": traj["actions"][i],
                    "old_prob": traj["action_probs"][i],
                    "advantage": traj["advantages"][i],
                    "return": traj["returns"][i]
                })

        # 打乱数据
        np.random.shuffle(all_data)

        if not all_data:
            print("⚠️  无有效数据，跳过更新", flush=True)
            return {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy_loss": 0.0}

        # 转换为张量
        batch_old_probs = torch.tensor([d["old_prob"] for d in all_data],
                                       dtype=torch.float32, device=self.device)
        batch_advantages = torch.tensor([d["advantage"] for d in all_data],
                                        dtype=torch.float32, device=self.device)
        batch_returns = torch.tensor([d["return"] for d in all_data],
                                     dtype=torch.float32, device=self.device)

        # 计算新概率和状态值（需要梯度）
        batch_new_probs = []
        batch_values = []
        batch_entropies = []

        for data in all_data:
            state = data["state"]
            action = data["action"]
            candidates = self.env.get_candidate_codons(state["current_amino"])

            if not candidates or action not in candidates:
                continue

            # 获取动作概率（需要梯度）
            action_probs, state_value = self.policy_net.get_action_prob(
                state, candidates, self.env.codon_weights, requires_grad=True
            )

            # 找到动作对应的索引
            action_idx = candidates.index(action)

            # 存储新概率
            batch_new_probs.append(action_probs[action_idx])
            batch_values.append(state_value)

            # 计算熵
            entropy = -torch.sum(action_probs * torch.log(action_probs + 1e-8))
            batch_entropies.append(entropy)

        if not batch_new_probs:
            print("⚠️  无有效动作概率，跳过更新", flush=True)
            return {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy_loss": 0.0}

        # 堆叠张量
        batch_new_probs = torch.stack(batch_new_probs).to(self.device)
        batch_values = torch.stack(batch_values).to(self.device)
        batch_entropies = torch.stack(batch_entropies).to(self.device)

        # 截断匹配长度
        min_len = min(len(batch_new_probs), len(batch_old_probs))
        batch_new_probs = batch_new_probs[:min_len]
        batch_values = batch_values[:min_len]
        batch_entropies = batch_entropies[:min_len]
        batch_old_probs = batch_old_probs[:min_len]
        batch_advantages = batch_advantages[:min_len]
        batch_returns = batch_returns[:min_len]

        # 检查张量数据类型
        batch_new_probs = batch_new_probs.float()
        batch_values = batch_values.float()
        batch_entropies = batch_entropies.float()
        batch_old_probs = batch_old_probs.float()
        batch_advantages = batch_advantages.float()
        batch_returns = batch_returns.float()

        # PPO损失计算
        ratio = batch_new_probs / (batch_old_probs + 1e-8)
        surr1 = ratio * batch_advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # 价值损失
        value_loss = F.mse_loss(batch_values, batch_returns)

        # 熵损失
        entropy_loss = -torch.mean(batch_entropies)

        # 总损失
        total_loss = (policy_loss +
                      self.value_coef * value_loss +
                      self.entropy_coef * entropy_loss)

        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        print(f"✅ 策略更新完成: 总损失={total_loss.item():.4f}, "
              f"策略损失={policy_loss.item():.4f}, 价值损失={value_loss.item():.4f}", flush=True)

        return {
            "total_loss": total_loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy_loss": entropy_loss.item()
        }

    def _update_best_sequences(self, seq_info, epoch):
        """更新最佳序列记录"""
        mfe_abs = seq_info["mfe_abs"]
        gc_content = seq_info["gc_content"]
        reward = seq_info["reward"]
        rare_count = seq_info["rare_count"]

        # 平衡得分（GC权重最高）
        balanced_score = (
                (gc_content * 3.0) +  # GC权重最高
                (mfe_abs / 800) * 1.0 +  # MFE权重
                seq_info["cai"] * 0.1 +
                seq_info["tai"] * 0.05 +
                seq_info["csi"] * 0.1 -
                (rare_count * 0.3)  # 稀有密码子惩罚
        )

        # 更新最佳MFE
        if mfe_abs > self.best_sequences["best_mfe"]["mfe_abs"]:
            self.best_sequences["best_mfe"] = {
                "mfe_abs": mfe_abs,
                "seq": seq_info["sequence"],
                "epoch": epoch,
                "metrics": seq_info
            }

        # 更新最佳GC
        if gc_content > self.best_sequences["best_gc"]["gc_content"]:
            self.best_sequences["best_gc"] = {
                "gc_content": gc_content,
                "seq": seq_info["sequence"],
                "epoch": epoch,
                "metrics": seq_info
            }

        # 更新最佳硬性GC达标序列（GC≥50%）
        if gc_content >= 0.50 and gc_content > self.best_sequences["best_hard_gc"]["gc_content"]:
            self.best_sequences["best_hard_gc"] = {
                "gc_content": gc_content,
                "seq": seq_info["sequence"],
                "epoch": epoch,
                "metrics": seq_info
            }

        # 更新最佳高GC的MFE
        if gc_content >= 0.50 and mfe_abs > self.best_sequences["best_gc_mfe"]["mfe_abs"]:
            self.best_sequences["best_gc_mfe"] = {
                "mfe_abs": mfe_abs,
                "seq": seq_info["sequence"],
                "epoch": epoch,
                "metrics": seq_info,
                "gc_content": gc_content
            }

        # 更新最佳奖励
        if reward > self.best_sequences["best_reward"]["reward"]:
            self.best_sequences["best_reward"] = {
                "reward": reward,
                "seq": seq_info["sequence"],
                "epoch": epoch,
                "metrics": seq_info
            }

        # 更新最佳平衡
        if balanced_score > self.best_sequences["best_balanced"]["score"]:
            self.best_sequences["best_balanced"] = {
                "score": balanced_score,
                "seq": seq_info["sequence"],
                "epoch": epoch,
                "metrics": seq_info
            }

    def train(self):
        """训练循环"""
        print(f"\n🎯 开始强制GC≥50%训练：{self.epochs}轮，每轮{self.batch_size}条序列", flush=True)
        print(f"🎯 硬性要求: GC≥{METRIC_TARGETS['GC_HARD_MIN'] * 100:.0f}%", flush=True)
        print(f"🎯 优化目标: GC≥{METRIC_TARGETS['GC_TARGET_MIN'] * 100:.0f}% |MFE|≥{METRIC_TARGETS['MFE_ABS_MIN']}",
              flush=True)
        print(
            f"🎯 参考序列: GC={self._calculate_gc(self.reference_seq['dna']):.1%}, |MFE|={abs(self.reference_seq['mfe']):.1f}",
            flush=True)

        # 保存训练配置
        self._save_training_config()

        # 训练循环
        best_mfe_history = []
        best_gc_history = []
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            print(f"\n{'=' * 60}", flush=True)
            print(f"📌 第{epoch}/{self.epochs}轮训练", flush=True)
            print(f"{'=' * 60}", flush=True)

            try:
                # 收集轨迹
                trajectories, avg_metrics, exploration_rate = self._collect_trajectories(epoch)

                # 更新策略
                loss_info = self._update_policy(trajectories)

                # 学习率调整
                self.scheduler.step()

                # 记录日志
                self._update_train_log(epoch, avg_metrics, loss_info, exploration_rate)

                # 保存训练进度
                self._save_training_progress(epoch)

                # 早停检查
                current_best_mfe = self.best_sequences["best_mfe"]["mfe_abs"]
                current_best_gc = self.best_sequences["best_gc"]["gc_content"]
                current_best_hard_gc = self.best_sequences["best_hard_gc"]["gc_content"]
                current_best_gc_mfe = self.best_sequences["best_gc_mfe"]["mfe_abs"]

                best_mfe_history.append(current_best_mfe)
                best_gc_history.append(current_best_gc)

                if len(best_mfe_history) > 15:
                    recent_mfe_improvement = max(best_mfe_history[-5:]) - max(best_mfe_history[-15:-5])
                    recent_gc_improvement = max(best_gc_history[-5:]) - max(best_gc_history[-15:-5])

                    if recent_mfe_improvement < 30 and recent_gc_improvement < 0.02:
                        patience_counter += 1
                        print(f"⚠️  早停计数: {patience_counter}/{RL_HYPERPARAMS['early_stop_patience']} (改进有限)",
                              flush=True)
                    else:
                        patience_counter = 0

                    if patience_counter >= RL_HYPERPARAMS["early_stop_patience"]:
                        print(f"🚨 早停触发: MFE和GC连续改进不足", flush=True)
                        break

                # 目标达成检查
                if current_best_hard_gc >= 0.50:
                    print(f"🎉 硬性GC目标达成: GC≥50%!", flush=True)

                    if current_best_hard_gc >= METRIC_TARGETS["GC_TARGET_MIN"]:
                        print(f"🎉 优化GC目标达成: GC≥55%!", flush=True)

                if (current_best_hard_gc >= METRIC_TARGETS["GC_TARGET_MIN"] and
                        current_best_gc_mfe >= 500):
                    print(f"🎉 初步MFE目标达成: |MFE|≥500!", flush=True)

                if (current_best_hard_gc >= METRIC_TARGETS["GC_TARGET_MIN"] and
                        current_best_gc_mfe >= METRIC_TARGETS["MFE_ABS_TARGET"] and
                        avg_metrics["avg_rare_count"] == 0):
                    print(f"🎉 主要目标达成！停止训练", flush=True)
                    break

                print(f"\n📊 第{epoch}轮总结:", flush=True)
                print(f"   最佳|MFE|历史: {current_best_mfe:.1f}", flush=True)
                print(f"   最佳GC历史: {current_best_gc:.1%}", flush=True)
                print(f"   硬性GC达标历史: {current_best_hard_gc:.1%}", flush=True)
                print(f"   高GC最佳|MFE|: {current_best_gc_mfe:.1f}", flush=True)
                print(f"   学习率: {self.scheduler.get_last_lr()[0]:.2e}", flush=True)

            except Exception as e:
                print(f"❌ 第{epoch}轮训练出错: {str(e)}", flush=True)
                import traceback
                traceback.print_exc()
                break

        # 保存最终结果
        self._save_final_results()

        print(f"\n✅ 训练完成！结果保存在: {self.output_dir}", flush=True)

        return self.best_sequences

    def _update_train_log(self, epoch, avg_metrics, loss_info, exploration_rate):
        """更新训练日志"""
        self.train_log["epoch"].append(epoch)
        self.train_log["avg_reward"].append(avg_metrics["avg_reward"])
        self.train_log["avg_cai"].append(avg_metrics["avg_cai"])
        self.train_log["avg_tai"].append(avg_metrics["avg_tai"])
        self.train_log["avg_csi"].append(avg_metrics["avg_csi"])
        self.train_log["avg_mfe_abs"].append(avg_metrics["avg_mfe_abs"])
        self.train_log["avg_gc"].append(avg_metrics["avg_gc_content"])
        self.train_log["best_mfe"].append(avg_metrics["best_mfe"])
        self.train_log["best_gc"].append(avg_metrics["best_gc"])
        self.train_log["meet_target_rate"].append(avg_metrics["meet_target_rate"])
        self.train_log["total_loss"].append(loss_info["total_loss"])
        self.train_log["policy_loss"].append(loss_info["policy_loss"])
        self.train_log["value_loss"].append(loss_info["value_loss"])
        self.train_log["entropy_loss"].append(loss_info["entropy_loss"])
        self.train_log["exploration_rate"].append(exploration_rate)
        self.train_log["rare_codon_count"].append(avg_metrics["avg_rare_count"])
        self.train_log["gc_content"].append(avg_metrics["avg_gc_content"])
        self.train_log["mfe_improvement"].append(avg_metrics["avg_mfe_improvement"])
        self.train_log["gc_improvement"].append(avg_metrics["avg_gc_improvement"])

    def _save_training_config(self):
        """保存训练配置"""
        config_file = os.path.join(self.output_dir, "training_config.txt")

        with open(config_file, 'w') as f:
            f.write("增强版PPO训练配置（强制GC≥50%优化）\n")
            f.write("=" * 50 + "\n")
            f.write(f"时间戳: {self.timestamp}\n")
            f.write(f"蛋白质长度: {self.env.protein_len}\n")
            f.write(f"训练轮次: {self.epochs}\n")
            f.write(f"批次大小: {self.batch_size}\n")
            f.write(f"学习率: {RL_HYPERPARAMS['learning_rate']}\n")
            f.write(f"设备: {self.device}\n")

            f.write("\n硬性指标目标:\n")
            f.write(f"  GC_HARD_MIN: {METRIC_TARGETS['GC_HARD_MIN']} (强制GC≥50%)\n")

            f.write("\n优化指标目标:\n")
            for key, value in METRIC_TARGETS.items():
                if key != "GC_HARD_MIN":
                    f.write(f"  {key}: {value}\n")

            f.write("\n奖励权重（GC强制约束）:\n")
            f.write(f"  GC增量权重: {ENHANCED_REWARD_WEIGHTS['gc_increment']}\n")
            f.write(f"  GC低于50%惩罚: {ENHANCED_REWARD_WEIGHTS['gc_below_hard_min']}\n")
            f.write(f"  MFE增量权重: {ENHANCED_REWARD_WEIGHTS['mfe_increment']}\n")

        print(f"📋 训练配置已保存: {config_file}", flush=True)

    def _save_epoch_sequences(self, epoch, sequences):
        """保存本轮序列数据"""
        if not sequences:
            return

        df = pd.DataFrame(sequences)
        filename = f"epoch_{epoch:03d}_sequences.xlsx"
        filepath = os.path.join(self.output_dir, filename)

        df.to_excel(filepath, index=False)
        print(f"💾 第{epoch}轮序列数据已保存: {filename}", flush=True)

    def _save_training_progress(self, epoch):
        """保存训练进度"""
        progress_file = os.path.join(self.output_dir, "training_progress.xlsx")

        progress_df = pd.DataFrame(self.train_log)
        progress_df.to_excel(progress_file, index=False)

    def _save_final_results(self):
        """保存最终结果"""
        # 保存模型
        model_path = PATH_CONFIG["save_policy_path"]
        torch.save({
            'model_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_log': self.train_log,
            'best_sequences': self.best_sequences
        }, model_path)
        print(f"✅ 模型保存至: {model_path}", flush=True)

        # 保存最佳序列
        best_file = os.path.join(self.output_dir, "best_sequences.txt")
        with open(best_file, 'w') as f:
            f.write("最佳序列信息（强制GC≥50%优化）\n")
            f.write("=" * 50 + "\n")

            for key, value in self.best_sequences.items():
                if value.get("seq"):
                    f.write(f"\n{key}:\n")
                    f.write(f"  轮次: {value['epoch']}\n")
                    if "mfe_abs" in value:
                        f.write(f"  |MFE|: {value['mfe_abs']:.1f}\n")
                    if "gc_content" in value:
                        f.write(f"  GC含量: {value['gc_content']:.1%}\n")
                    if "metrics" in value:
                        metrics = value["metrics"]
                        f.write(f"  CAI: {metrics['cai']:.4f}\n")
                        f.write(f"  TAI: {metrics['tai']:.4f}\n")
                        f.write(f"  CSI: {metrics['csi']:.4f}\n")
                        if "rare_count" in metrics:
                            f.write(f"  稀有密码子: {metrics['rare_count']}\n")

        print(f"📄 最佳序列已保存: {best_file}", flush=True)


# 主程序
if __name__ == "__main__":
    try:
        print("=" * 60, flush=True)
        print("🚀 启动强制GC≥50%密码子优化训练", flush=True)
        print("=" * 60, flush=True)

        # 目标蛋白质序列
        target_protein = "MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENKCNGTDAKVKLIKQELDKYKNAVTELQLLMQSTPATGSGSAICSGVAVCKVLHLEGEVNKIKSALLSTNKAVVSLSNGVSVLTFKVLDLKNYIDKQLLPILNKQSCSISNIETVIEFQQKNNRLLEITREFSVNAGVTTPVSTYMLTNSELLSLINDMPITNDQKKLMSNNVQIVRQQSYSIMCIIKEEVLAYVVQLPLYGVIDTPCWKLHTSPLCTTNTKEGSNICLTRTDRGWYCDNAGSVSFFPQAETCKVQSNRVFCDTMNSRTLPSEVNLCNVDIFNPKYDCKIMTSKTDVSSSVITSLGAIVSCYGKTKCTASNKNRGIIKTFSNGCDYVSNKGVDTVSVGNTLYCVNKQEGKSLYVKGEPIINFYDPLVFPSDEFDASISQVNEKINQSLAFIRKSDELLHNVNAGKSTTNIMITTIIIVIIVILLSLIAVGLLLY"

        print(f"🎯 目标蛋白质序列长度: {len(target_protein)} 个氨基酸", flush=True)

        # 创建训练器
        trainer = PPOEnhancedTrainer(target_protein)

        # 开始训练
        best_sequences = trainer.train()

        print("\n" + "=" * 60, flush=True)
        print("🏁 训练完成！", flush=True)

        # 显示最佳结果
        if best_sequences["best_hard_gc"]["seq"]:
            best = best_sequences["best_hard_gc"]
            print(f"\n🏆 最佳硬性GC序列 (第{best['epoch']}轮):", flush=True)
            print(f"   GC含量: {best['gc_content']:.1%}", flush=True)
            if "metrics" in best:
                print(f"   |MFE|: {best['metrics']['mfe_abs']:.1f}", flush=True)
                print(f"   CAI: {best['metrics']['cai']:.4f}", flush=True)
                print(f"   TAI: {best['metrics']['tai']:.4f}", flush=True)
                print(f"   CSI: {best['metrics']['csi']:.4f}", flush=True)
                print(f"   稀有密码子: {best['metrics']['rare_count']}", flush=True)

            # 对比参考序列
            ref_gc = trainer._calculate_gc(REFERENCE_SEQUENCE['dna'])
            if best['gc_content'] >= ref_gc:
                gc_improvement = best['gc_content'] - ref_gc
                print(f"\n📊 与参考序列对比: GC含量提高 {gc_improvement:+.1%}", flush=True)
            else:
                gc_deficit = ref_gc - best['gc_content']
                print(f"\n⚠️  与参考序列对比: GC含量低 {gc_deficit:.1%}", flush=True)

            if best['gc_content'] >= METRIC_TARGETS["GC_HARD_MIN"]:
                print(f"\n✅ 硬性GC目标达成: GC ≥ {METRIC_TARGETS['GC_HARD_MIN'] * 100:.0f}%!", flush=True)
            else:
                print(f"\n❌ 硬性GC目标未达成，需继续优化", flush=True)

        print("=" * 60, flush=True)

    except Exception as e:
        print(f"\n❌ 程序执行失败: {str(e)}", flush=True)
        import traceback

        traceback.print_exc()