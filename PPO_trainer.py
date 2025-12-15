"""
PPO_trainer.py - 基于PPO的密码子优化训练器
简化修正版本：专注于解决维度问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import os
import time
import json
from datetime import datetime
from collections import deque
import warnings
warnings.filterwarnings('ignore')

# 导入修改后的模块
from policy_network import PolicyNetwork
from rl_environment import FinalMetricsCodonEnv


def load_codon_table(filepath):
    """加载密码子表 - 修复版本"""
    import pandas as pd
    print(f"📥 正在加载密码子表：{filepath}")

    try:
        df = pd.read_excel(filepath)
        print(f"📋 密码子表列名：{list(df.columns)}")
        print(f"📊 数据形状：{df.shape}")

        codon_table = []
        valid_codons = 0
        amino_acids = set()

        # 显示前几行数据以检查
        print("\n🔍 数据预览（前5行）：")
        print(df.head())

        # 检查列名，处理可能的列名问题
        column_mapping = {
            'condon': ['condon', 'codon', 'Codon', 'CODON'],
            'name': ['name', 'aa', 'AA', 'amino_acid', 'Amino Acid'],
            'CSI': ['CSI', 'csi'],
            'tRNA': ['tRNA', 'trna'],
            'tRNAnum': ['tRNAnum', 'trnanum', 'tRNA_num'],
            'TAI': ['TAI', 'tai'],
            'tRNAsum': ['tRNAsum', 'trnasum', 'tRNA_sum'],
            'gengnum': ['gengnum', 'genenum'],
            'CAI': ['CAI', 'cai']
        }

        # 查找实际的列名
        actual_columns = {}
        for standard_name, possible_names in column_mapping.items():
            for possible_name in possible_names:
                if possible_name in df.columns:
                    actual_columns[standard_name] = possible_name
                    break
            else:
                print(f"⚠️  警告：未找到列 {standard_name}，使用默认值")
                actual_columns[standard_name] = None

        print(f"🔍 识别到的列映射：{actual_columns}")

        for idx, row in df.iterrows():
            # 检查必需列
            if actual_columns['condon'] is None or actual_columns['name'] is None:
                print(f"❌ 缺少必需的列 'condon' 或 'name'")
                return None

            codon = str(row[actual_columns['condon']]).strip().upper()
            amino_acid = str(row[actual_columns['name']]).strip()

            # 跳过空值或无效值
            if pd.isna(codon) or codon == '' or pd.isna(amino_acid) or amino_acid == '':
                continue

            # 跳过终止密码子
            if codon in ['TAG', 'TGA', 'TAA', 'UAG', 'UGA', 'UAA']:
                if idx < 5:  # 只打印前几个终止密码子
                    print(f"ℹ️  第{idx + 1}行：终止密码子{codon}，跳过")
                continue

            # 确保密码子长度为3
            if len(codon) != 3:
                if idx < 5:  # 只打印前几个错误
                    print(f"⚠️  第{idx + 1}行：密码子'{codon}'长度不为3，跳过")
                continue

            # 安全地提取数值特征，处理转换错误
            def safe_float(value, default=0.0):
                try:
                    if pd.isna(value):
                        return default
                    # 尝试转换为浮点数
                    result = float(value)
                    # 检查是否为有效数值
                    if pd.isna(result) or result == float('inf') or result == float('-inf'):
                        return default
                    return result
                except (ValueError, TypeError):
                    # 如果转换失败，检查是否是字符串
                    if isinstance(value, str):
                        # 尝试去除可能的前缀/后缀
                        cleaned = value.strip()
                        # 如果是类似'0.5'的字符串
                        if cleaned.replace('.', '', 1).isdigit():
                            try:
                                return float(cleaned)
                            except:
                                return default
                    return default

            # 提取特征
            csi_val = safe_float(row[actual_columns['CSI']] if actual_columns['CSI'] else 0)
            trna_val = safe_float(row[actual_columns['tRNA']] if actual_columns['tRNA'] else 0)
            trnanum_val = safe_float(row[actual_columns['tRNAnum']] if actual_columns['tRNAnum'] else 0)
            tai_val = safe_float(row[actual_columns['TAI']] if actual_columns['TAI'] else 0)
            trnasum_val = safe_float(row[actual_columns['tRNAsum']] if actual_columns['tRNAsum'] else 0)
            gengnum_val = safe_float(row[actual_columns['gengnum']] if actual_columns['gengnum'] else 0)
            cai_val = safe_float(row[actual_columns['CAI']] if actual_columns['CAI'] else 0)

            # 验证数值范围
            csi_val = max(0, min(csi_val, 1)) if csi_val != 0 else 0
            cai_val = max(0, min(cai_val, 1)) if cai_val != 0 else 0

            codon_info = {
                'condon': codon,
                'name': amino_acid,
                'CSI': csi_val,
                'tRNA': trna_val,
                'tRNAnum': trnanum_val,
                'TAI': tai_val,
                'tRNAsum': trnasum_val,
                'gengnum': gengnum_val,
                'CAI': cai_val
            }

            codon_table.append(codon_info)
            valid_codons += 1
            amino_acids.add(amino_acid)

        print(f"✅ 密码子表加载完成：有效密码子数 {valid_codons} | 覆盖氨基酸：{sorted(list(amino_acids))}")

        # 统计每个氨基酸的密码子数
        aa_codon_counts = {}
        for info in codon_table:
            aa = info['name']
            aa_codon_counts[aa] = aa_codon_counts.get(aa, 0) + 1

        print(f"📊 氨基酸密码子统计：")
        for aa, count in sorted(aa_codon_counts.items()):
            print(f"  {aa}: {count}个密码子")

        return codon_table

    except Exception as e:
        print(f"❌ 加载密码子表失败：{e}")
        import traceback
        traceback.print_exc()
        return None


class PPOTrainer:
    """基于最终指标的PPO训练器"""

    def __init__(self, amino_seq, codon_table, config):
        self.amino_seq = amino_seq
        self.codon_table = codon_table
        self.config = config

        # 训练参数
        self.learning_rate = config.get('learning_rate', 1e-4)
        self.gamma = config.get('gamma', 0.99)
        self.clip_epsilon = config.get('epsilon', 0.2)
        self.ppo_epochs = config.get('ppo_epochs', 4)
        self.batch_size = config.get('batch_size', 16)
        self.total_epochs = config.get('total_epochs', 100)
        self.target_mfe = config.get('target_mfe', 700.0)

        # 设备设置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 使用设备: {self.device}")

        # 初始化环境
        print("🚀 初始化最终指标优化环境...")
        self.env = FinalMetricsCodonEnv(
            amino_seq=amino_seq,
            codon_table=codon_table,
            max_codons_per_aa=6
        )

        # 计算氨基酸词汇表大小
        amino_vocab_size = len(self.env.amino_vocab)

        # 初始化策略网络
        self.policy_net = PolicyNetwork(
            amino_vocab_size=amino_vocab_size,
            codon_vocab_size=65,
            amino_embed_dim=128,
            codon_embed_dim=32,
            hidden_dim=512,
            num_heads=8,
            num_layers=3,
            dropout=0.1,
            max_seq_len=len(amino_seq),
            codon_feature_dim=10
        ).to(self.device)

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)

        # 训练记录
        self.epoch_rewards = []
        self.epoch_metrics = []
        self.best_reward = -float('inf')
        self.best_metrics = None
        self.best_codon_seq = None

        # 创建输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"final_metrics_training_{timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)

        print("✅ 训练器初始化完成")

    def select_action(self, state, explore=True):
        """选择动作"""
        amino_seq, reference_features, candidate_codons_info = state

        # 确保数据在正确的设备上
        amino_seq = amino_seq.to(self.device)
        reference_features = reference_features.to(self.device)
        candidate_codons_info = candidate_codons_info.to(self.device)

        try:
            # 获取动作概率
            action_probs, state_value = self.policy_net.get_action_prob(
                (amino_seq, reference_features, candidate_codons_info),
                requires_grad=False
            )

            # 获取当前氨基酸位置
            position = self.env.current_position
            seq_len = action_probs.shape[1]

            if position < seq_len:
                # 获取当前氨基酸对应的候选密码子概率
                position_probs = action_probs[0, position, :]

                # 检查是否有有效的概率
                if torch.sum(position_probs) > 0:
                    if explore:
                        # 探索：根据概率分布采样
                        dist = Categorical(position_probs)
                        action = dist.sample()
                    else:
                        # 利用：选择概率最高的动作
                        action = torch.argmax(position_probs)

                    action_prob = position_probs[action]
                    return action.item(), action_prob.item(), state_value.item()

            # 默认回退：随机选择
            max_actions = action_probs.shape[2] if len(action_probs.shape) > 2 else 6
            action = np.random.randint(0, max_actions)
            action_prob = 1.0 / max_actions
            return action, action_prob, state_value.item()

        except Exception as e:
            print(f"⚠️  选择动作时出错：{e}")
            max_actions = 6
            action = np.random.randint(0, max_actions)
            action_prob = 1.0 / max_actions
            return action, action_prob, 0.0

    def collect_trajectory(self, epoch):
        """收集一条轨迹"""
        states, actions, action_probs, rewards, values = [], [], [], [], []

        # 重置环境
        state = self.env.reset()
        done = False
        total_reward = 0

        # 收集轨迹
        step_count = 0
        max_steps = len(self.amino_seq)

        while not done and step_count < max_steps:
            try:
                # 选择动作
                action, action_prob, value = self.select_action(state, explore=True)

                # 执行动作
                next_state, reward, done, info = self.env.step(action)

                # 存储轨迹
                states.append(state)
                actions.append(action)
                action_probs.append(action_prob)
                rewards.append(reward)
                values.append(value)

                state = next_state
                total_reward += reward
                step_count += 1

                # 打印进度
                if step_count % 100 == 0:
                    print(f"  ↳ 步骤 {step_count}/{len(self.amino_seq)}")

            except Exception as e:
                print(f"⚠️  收集轨迹时出错（步骤{step_count}）：{e}")
                done = True
                break

        # 计算最终指标
        final_metrics = self.env.calculate_final_metrics(
            self.env.amino_seq,
            self.env.current_codon_seq
        )

        trajectory = {
            'states': states,
            'actions': actions,
            'action_probs': action_probs,
            'rewards': rewards,
            'values': values,
            'total_reward': total_reward
        }

        return trajectory, final_metrics, self.env.current_codon_seq

    def train_step(self, trajectory):
        """执行一步PPO训练"""
        # 从轨迹中提取数据
        states = trajectory['states']
        actions = trajectory['actions']
        old_action_probs = trajectory['action_probs']
        rewards = trajectory['rewards']
        old_values = trajectory['values']

        # 计算折扣回报
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        old_action_probs = torch.tensor(old_action_probs, dtype=torch.float32).to(self.device)
        old_values = torch.tensor(old_values, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)

        # 计算优势函数
        advantages = returns - old_values

        # 标准化优势函数
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO更新
        policy_losses, value_losses = [], []

        for _ in range(self.ppo_epochs):
            # 重新计算新策略的动作概率
            new_action_probs = []
            new_values = []

            for i, state in enumerate(states):
                if i >= len(actions):
                    continue

                amino_seq, reference_features, candidate_codons_info = state

                # 移动到设备
                amino_seq = amino_seq.to(self.device)
                reference_features = reference_features.to(self.device)
                candidate_codons_info = candidate_codons_info.to(self.device)

                # 获取新策略的动作概率
                action_probs, state_value = self.policy_net.get_action_prob(
                    (amino_seq, reference_features, candidate_codons_info),
                    requires_grad=True
                )

                # 获取对应位置的动作概率
                position = min(i, action_probs.shape[1] - 1)
                if position < action_probs.shape[1] and actions[i] < action_probs.shape[2]:
                    new_action_prob = action_probs[0, position, actions[i]]
                    new_action_probs.append(new_action_prob)
                    new_values.append(state_value)

            if not new_action_probs:
                continue

            new_action_probs = torch.stack(new_action_probs)
            new_values = torch.stack(new_values).squeeze()

            # 确保维度匹配
            if len(new_values) < len(returns):
                pad_len = len(returns) - len(new_values)
                new_values = torch.cat([new_values, torch.zeros(pad_len).to(self.device)])
                new_action_probs = torch.cat([new_action_probs, torch.zeros(pad_len).to(self.device)])
                advantages = advantages[:len(new_values)]
                returns = returns[:len(new_values)]
                old_action_probs = old_action_probs[:len(new_values)]

            # 计算概率比
            ratio = torch.exp(torch.log(new_action_probs + 1e-10) -
                            torch.log(old_action_probs[:len(new_action_probs)] + 1e-10))

            # PPO裁剪目标
            surr1 = ratio * advantages[:len(ratio)]
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages[:len(ratio)]

            # 策略损失
            policy_loss = -torch.min(surr1, surr2).mean()

            # 价值损失
            value_loss = F.mse_loss(new_values, returns[:len(new_values)])

            # 总损失
            loss = policy_loss + 0.5 * value_loss

            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
            self.optimizer.step()

            # 记录损失
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())

        return {
            'policy_loss': np.mean(policy_losses) if policy_losses else 0,
            'value_loss': np.mean(value_losses) if value_losses else 0,
            'total_loss': (np.mean(policy_losses) + 0.5 * np.mean(value_losses)) if policy_losses else 0
        }

    def train(self):
        """主训练循环"""
        print(f"\n🎯 开始基于最终指标的PPO训练")
        print(f"🎯 目标: |MFE| ≥ {self.target_mfe} (参考: {self.env.reference_metrics['MFE']:.1f})")
        print(f"🎯 批次大小: {self.batch_size}, 总轮次: {self.total_epochs}")

        # 保存训练配置
        config_path = os.path.join(self.output_dir, 'training_config.txt')
        with open(config_path, 'w') as f:
            f.write(f"训练配置:\n")
            f.write(f"氨基酸序列长度: {len(self.amino_seq)}\n")
            f.write(f"学习率: {self.learning_rate}\n")
            f.write(f"折扣因子: {self.gamma}\n")
            f.write(f"PPO裁剪参数: {self.clip_epsilon}\n")
            f.write(f"PPO更新轮次: {self.ppo_epochs}\n")
            f.write(f"批次大小: {self.batch_size}\n")
            f.write(f"总训练轮次: {self.total_epochs}\n")
            f.write(f"目标|MFE|: {self.target_mfe}\n")
            f.write(f"参考指标: {self.env.reference_metrics}\n")

        print(f"📋 训练配置已保存: {config_path}")
        print("\n" + "="*60)

        # 训练循环
        for epoch in range(1, self.total_epochs + 1):
            print(f"\n📌 第 {epoch}/{self.total_epochs} 轮")
            print("="*60)

            try:
                start_time = time.time()

                # 收集轨迹
                print("📥 收集轨迹...")
                trajectory, final_metrics, codon_seq = self.collect_trajectory(epoch)
                total_reward = trajectory['total_reward']

                # 保存训练记录
                self.epoch_rewards.append(total_reward)
                self.epoch_metrics.append(final_metrics)

                # PPO训练
                print("⚙️  PPO训练...")
                loss_info = self.train_step(trajectory)

                # 更新最佳记录
                if total_reward > self.best_reward:
                    self.best_reward = total_reward
                    self.best_metrics = final_metrics.copy()
                    self.best_codon_seq = codon_seq

                    # 保存最佳模型
                    best_model_path = os.path.join(self.output_dir, 'best_model.pth')
                    self.policy_net.save_model(best_model_path)

                    # 保存最佳序列和指标
                    best_seq_path = os.path.join(self.output_dir, 'best_sequence.txt')
                    with open(best_seq_path, 'w') as f:
                        f.write(f"最佳序列 (奖励: {self.best_reward:.2f})\n")
                        f.write(f"生成轮次: {epoch}\n")
                        f.write(f"指标: {json.dumps(self.best_metrics, indent=2)}\n")
                        f.write(f"\n密码子序列:\n{self.best_codon_seq}\n")

                    print(f"🏆 新的最佳奖励: {self.best_reward:.2f}")
                    print(f"   |MFE|: {final_metrics.get('MFE', 0):.1f}, GC: {final_metrics.get('GC', 0):.1f}%")
                    print(f"   模型已保存到: {best_model_path}")

                # 打印训练信息
                epoch_time = time.time() - start_time
                print(f"✅ 第 {epoch} 轮完成")
                print(f"   耗时: {epoch_time:.1f}秒")
                print(f"   奖励: {total_reward:.2f} (最佳: {self.best_reward:.2f})")
                print(f"   策略损失: {loss_info['policy_loss']:.4f}, 价值损失: {loss_info['value_loss']:.4f}")
                print(f"   最终指标: |MFE|={final_metrics.get('MFE', 0):.1f}, GC={final_metrics.get('GC', 0):.1f}%")
                print(f"   CAI={final_metrics.get('CAI', 0):.3f}, TAI={final_metrics.get('TAI', 0):.3f}")

                # 检查是否达到目标
                if final_metrics.get('MFE', 0) >= self.target_mfe:
                    print(f"\n🎉 达到目标 |MFE| ≥ {self.target_mfe}!")
                    break

            except Exception as e:
                print(f"❌ 第 {epoch} 轮训练出错: {e}")
                import traceback
                traceback.print_exc()

                if epoch > 1:
                    print("🔄 尝试恢复训练...")
                    try:
                        self.env = FinalMetricsCodonEnv(
                            amino_seq=self.amino_seq,
                            codon_table=self.codon_table,
                            max_codons_per_aa=6
                        )
                    except Exception as e2:
                        print(f"❌ 恢复失败: {e2}")
                        break

        # 训练完成
        print("\n" + "="*60)
        print("🏁 训练完成!")

        # 保存最终模型
        final_path = os.path.join(self.output_dir, 'final_model.pth')
        torch.save({
            'policy_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metrics': self.best_metrics,
            'best_reward': self.best_reward,
            'best_codon_seq': self.best_codon_seq,
            'config': self.config,
            'epoch_rewards': self.epoch_rewards,
            'epoch_metrics': self.epoch_metrics
        }, final_path)

        # 保存训练记录
        log_path = os.path.join(self.output_dir, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump({
                'epoch_rewards': self.epoch_rewards,
                'epoch_metrics': self.epoch_metrics,
                'best_reward': self.best_reward,
                'best_metrics': self.best_metrics,
                'training_config': self.config
            }, f, indent=2)

        print(f"\n💾 最终模型已保存: {final_path}")
        print(f"📊 训练日志已保存: {log_path}")
        print(f"📁 所有输出文件保存在: {os.path.abspath(self.output_dir)}")

        return {
            'best_reward': self.best_reward,
            'best_metrics': self.best_metrics,
            'best_codon_seq': self.best_codon_seq,
            'output_dir': self.output_dir
        }


def main():
    """主函数"""
    # 加载密码子表
    codon_table_path = "D:\\pzc\\Pycharm\\pzcpycharm\\PythonProject\\SOUREdata\\wuzhong-data\\MUS\\Muscondonusetable.xlsx"
    codon_table = load_codon_table(codon_table_path)

    if not codon_table:
        print("❌ 无法加载密码子表")
        return

    # 使用你的蛋白质序列（可先测试短序列）
    protein_seq = "MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENKCNGTDAKVKLIKQELDKYKNAVTELQLLMQSTPATGSGSAICSGVAVCKVLHLEGEVNKIKSALLSTNKAVVSLSNGVSVLTFKVLDLKNYIDKQLLPILNKQSCSISNIETVIEFQQKNNRLLEITREFSVNAGVTTPVSTYMLTNSELLSLINDMPITNDQKKLMSNNVQIVRQQSYSIMCIIKEEVLAYVVQLPLYGVIDTPCWKLHTSPLCTTNTKEGSNICLTRTDRGWYCDNAGSVSFFPQAETCKVQSNRVFCDTMNSRTLPSEVNLCNVDIFNPKYDCKIMTSKTDVSSSVITSLGAIVSCYGKTKCTASNKNRGIIKTFSNGCDYVSNKGVDTVSVGNTLYCVNKQEGKSLYVKGEPIINFYDPLVFPSDEFDASISQVNEKINQSLAFIRKSDELLHNVNAGKSTTNIMITTIIIVIIVILLSLIAVGLLLY"

    # 测试用短序列（可选）
    # protein_seq = "MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENK"

    print(f"\n🎯 目标蛋白质序列长度: {len(protein_seq)} 个氨基酸")
    print("="*60)
    print("🚀 启动基于最终指标的密码子优化训练")
    print("="*60)

    # 训练配置
    config = {
        'learning_rate': 1e-4,
        'gamma': 0.99,
        'epsilon': 0.2,
        'ppo_epochs': 4,
        'batch_size': 1,
        'total_epochs': 50,
        'target_mfe': 700.0
    }

    # 创建训练器
    trainer = PPOTrainer(protein_seq, codon_table, config)

    # 开始训练
    results = trainer.train()

    # 打印最佳结果
    print("\n" + "="*60)
    print("🏆 最佳结果总结")
    print("="*60)
    print(f"最佳奖励: {results['best_reward']:.2f}")
    if results['best_metrics']:
        print(f"最佳 |MFE|: {results['best_metrics'].get('MFE', 0):.1f}")
        print(f"最佳 GC%: {results['best_metrics'].get('GC', 0):.1f}")
        print(f"最佳 CAI: {results['best_metrics'].get('CAI', 0):.3f}")
        print(f"最佳 TAI: {results['best_metrics'].get('TAI', 0):.3f}")
    print(f"输出目录: {results['output_dir']}")


if __name__ == "__main__":
    main()