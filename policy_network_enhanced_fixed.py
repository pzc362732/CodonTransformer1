import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class EnhancedPolicyNetwork(nn.Module):
    def __init__(self, num_amino_acids=20, codon_embed_dim=32, hidden_dim=256):
        super().__init__()

        self.codon_embed_dim = codon_embed_dim
        self.hidden_dim = hidden_dim

        # 氨基酸嵌入层
        self.amino_embedding = nn.Embedding(num_amino_acids, codon_embed_dim)

        # 密码子特征提取器（输入8维特征）
        self.codon_feature_encoder = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # 上下文编码器
        self.context_encoder = nn.LSTM(
            input_size=codon_embed_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )

        # MFE优化器（修正输入维度）
        # 输入：密码子特征(128) + 当前指标(6) = 134维
        self.mfe_optimizer = nn.Sequential(
            nn.Linear(128 + 6, 64),  # 修正为134维输入
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        # 综合优化器（用于其他指标）
        # 输入：上下文向量(256) + 密码子特征(128) + 当前指标(6) = 390维
        self.comprehensive_optimizer = nn.Sequential(
            nn.Linear(hidden_dim + 128 + 6, 128),  # 256 + 128 + 6 = 390
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # 价值头
        # 输入：上下文向量(256) + 当前指标(6) = 262维
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim + 6, 64),  # 256 + 6 = 262
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # MFE权重计算器（动态调整MFE权重）
        self.mfe_weight_adapter = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, amino_seq, codon_features, current_metrics):
        """前向传播（加强MFE优化）"""
        batch_size = amino_seq.size(0)

        # 确保输入维度正确
        if amino_seq.dim() == 1:
            amino_seq = amino_seq.unsqueeze(0)

        # 1. 氨基酸嵌入
        amino_emb = self.amino_embedding(amino_seq)

        # 2. 上下文编码
        context_out, (h_n, c_n) = self.context_encoder(amino_emb)
        context_vector = context_out[:, -1, :]  # 取最后一个时间步

        # 3. 密码子特征编码
        codon_encoded = self.codon_feature_encoder(codon_features)

        # 4. 计算每个候选密码子的得分
        num_candidates = codon_encoded.size(1)
        candidate_scores_list = []

        for i in range(num_candidates):
            candidate_feat = codon_encoded[:, i, :]

            # 组合特征：密码子特征(128) + 当前指标(6) = 134维
            combined_codon_metrics = torch.cat([candidate_feat, current_metrics], dim=-1)

            # MFE优化得分（重点）
            mfe_score = self.mfe_optimizer(combined_codon_metrics)

            # 综合得分（其他指标）
            combined_all = torch.cat([context_vector, candidate_feat, current_metrics], dim=-1)
            comp_score = self.comprehensive_optimizer(combined_all)

            # 动态MFE权重（根据当前|MFE|值调整）
            mfe_weight = self.mfe_weight_adapter(current_metrics) * 3.0 + 2.0

            # 总得分：MFE得分权重最大，综合得分权重较小
            total_score = mfe_score * mfe_weight + comp_score * 0.3

            candidate_scores_list.append(total_score)

        candidate_scores = torch.stack(candidate_scores_list, dim=1).squeeze(-1)

        # 5. 状态价值
        state_value_input = torch.cat([context_vector, current_metrics], dim=-1)
        state_value = self.value_head(state_value_input)

        return candidate_scores, state_value

    def get_action_prob(self, state, candidate_codons, codon_weights_dict, requires_grad=True):
        """获取动作概率"""
        device = next(self.parameters()).device

        if not candidate_codons:
            uniform_probs = torch.ones(1, device=device) / 1.0
            return uniform_probs, torch.tensor(0.0, device=device)

        try:
            # 编码输入
            amino_seq = self._encode_amino_sequence(state).unsqueeze(0).to(device)
            codon_features = self._encode_codon_features(
                candidate_codons, codon_weights_dict
            ).unsqueeze(0).to(device)
            current_metrics = self._encode_current_metrics(
                state["current_metrics"]
            ).unsqueeze(0).to(device)

            # 检查维度
            if amino_seq.dim() == 1:
                amino_seq = amino_seq.unsqueeze(0)

            # 前向传播
            if requires_grad:
                candidate_scores, state_value = self.forward(
                    amino_seq, codon_features, current_metrics
                )
            else:
                with torch.no_grad():
                    candidate_scores, state_value = self.forward(
                        amino_seq, codon_features, current_metrics
                    )

            # Softmax得到概率
            action_probs = F.softmax(candidate_scores.squeeze(0), dim=0)

            return action_probs, state_value.squeeze()

        except Exception as e:
            print(f"❌ get_action_prob出错: {str(e)}", flush=True)

            # 返回均匀分布作为后备
            uniform_probs = torch.ones(len(candidate_codons), device=device) / len(candidate_codons)
            return uniform_probs, torch.tensor(0.0, device=device)

    def _encode_amino_sequence(self, state):
        """编码氨基酸序列"""
        amino_to_idx = {aa: idx for idx, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}

        generated_amino = state.get("generated_amino", "")

        # 转换为索引
        amino_indices = [amino_to_idx.get(aa, 0) for aa in generated_amino[-30:]]  # 只取最近30个

        # 填充到固定长度
        max_len = 30
        if len(amino_indices) < max_len:
            padding = [0] * (max_len - len(amino_indices))
            amino_indices = amino_indices + padding
        else:
            amino_indices = amino_indices[-max_len:]

        return torch.tensor(amino_indices, dtype=torch.long)

    def _encode_codon_features(self, candidate_codons, codon_weights_dict):
        """编码密码子特征（8维）"""
        features = []

        for codon in candidate_codons:
            cai = codon_weights_dict["cai_weights"].get(codon, 0.0)
            tai = codon_weights_dict["tai_weights"].get(codon, 0.0)
            csi = codon_weights_dict["csi_weights"].get(codon, 0.0)

            # GC含量（重点特征）
            gc_content = (codon.count('G') + codon.count('C')) / 3.0
            gc_pairs = codon.count('G') + codon.count('C')
            at_pairs = 3 - gc_pairs

            # 密码子稳定性评分（用于MFE优化）
            stability_score = gc_content * 2.0 + (cai + tai) * 0.2

            # 稀有性
            is_rare = 1.0 if codon in codon_weights_dict.get("rare_codons", {}) else 0.0

            # 密码子偏好得分（TAI相关）
            preference_score = tai * 0.5 + cai * 0.3 + csi * 0.2

            features.append([
                float(cai), float(tai), float(csi), float(gc_content),
                float(gc_pairs) / 3.0, float(at_pairs) / 3.0,
                float(stability_score), float(preference_score)
            ])

        return torch.tensor(features, dtype=torch.float32)

    def _encode_current_metrics(self, metrics):
        """编码当前指标（6维）"""
        mfe_value = metrics.get("MFE", 0.0)
        mfe_abs = abs(mfe_value) if not np.isnan(mfe_value) else 0.0

        return torch.tensor([
            float(metrics.get("CAI", 0.0)),
            float(metrics.get("TAI", 0.0)),
            float(metrics.get("CSI", 0.0)),
            float(mfe_abs),
            float(metrics.get("rare_ratio", 0.0)),
            float(metrics.get("current_step", 0.0)) / 510.0
        ], dtype=torch.float32)