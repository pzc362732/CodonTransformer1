import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class PositionalEncoding(nn.Module):
    """位置编码（修复维度匹配问题）"""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵 [1, max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]  # 正确的维度匹配
        return self.dropout(x)


class PolicyNetwork(nn.Module):
    def __init__(self, amino_vocab_size=23, codon_vocab_size=65,
                 amino_embed_dim=128, codon_embed_dim=32,
                 hidden_dim=512, num_heads=8, num_layers=3,
                 dropout=0.1, max_seq_len=2048, codon_feature_dim=10):

        super(PolicyNetwork, self).__init__()

        # 氨基酸嵌入层
        self.amino_embedding = nn.Embedding(amino_vocab_size, amino_embed_dim)

        # 参考序列编码器
        self.reference_feature_dim = 9  # 9个全局指标
        self.reference_encoder = nn.Sequential(
            nn.Linear(self.reference_feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, hidden_dim)
        )

        # 候选密码子特征编码器
        self.codon_feature_dim = codon_feature_dim
        self.codon_feature_encoder = nn.Sequential(
            nn.Linear(codon_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, codon_embed_dim)
        )

        # 氨基酸位置编码
        self.amino_pos_encoder = PositionalEncoding(amino_embed_dim, max_seq_len, dropout)

        # 组合特征的Transformer编码器
        self.combined_embed_dim = amino_embed_dim + hidden_dim + codon_embed_dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.combined_embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出层
        self.action_head = nn.Sequential(
            nn.Linear(self.combined_embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)  # 输出每个候选密码子的得分
        )

        self.value_head = nn.Sequential(
            nn.Linear(self.combined_embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)  # 状态价值
        )

        # 初始化参数
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(self, amino_seq, reference_features, candidate_codons_info):
        """
        前向传播

        参数:
            amino_seq: [batch_size, seq_len]
            reference_features: [batch_size, reference_feature_dim]
            candidate_codons_info: [batch_size, seq_len, max_codons_per_aa, codon_feature_dim]
        """
        # 确保输入维度正确
        batch_size = amino_seq.size(0)
        seq_len = amino_seq.size(1)

        # 1. 氨基酸嵌入
        amino_embeds = self.amino_embedding(amino_seq)  # [batch_size, seq_len, amino_embed_dim]
        amino_embeds = self.amino_pos_encoder(amino_embeds)  # [batch_size, seq_len, amino_embed_dim]

        # 2. 编码参考特征
        ref_encoded = self.reference_encoder(reference_features)  # [batch_size, hidden_dim]
        ref_encoded_expanded = ref_encoded.unsqueeze(1).expand(batch_size, seq_len,
                                                               -1)  # [batch_size, seq_len, hidden_dim]

        # 3. 处理候选密码子特征
        max_codons_per_aa = candidate_codons_info.size(2)

        # 重塑候选密码子特征用于编码
        codon_features_flat = candidate_codons_info.view(
            batch_size * seq_len * max_codons_per_aa, -1
        )  # [batch_size*seq_len*max_codons, codon_feature_dim]

        codon_embeds = self.codon_feature_encoder(
            codon_features_flat)  # [batch_size*seq_len*max_codons, codon_embed_dim]
        codon_embeds = codon_embeds.view(
            batch_size, seq_len, max_codons_per_aa, -1
        )  # [batch_size, seq_len, max_codons, codon_embed_dim]

        # 4. 组合特征
        # 扩展氨基酸和参考特征到每个候选密码子
        amino_embeds_expanded = amino_embeds.unsqueeze(2).expand(
            batch_size, seq_len, max_codons_per_aa, -1
        )  # [batch_size, seq_len, max_codons, amino_embed_dim]

        ref_encoded_expanded = ref_encoded_expanded.unsqueeze(2).expand(
            batch_size, seq_len, max_codons_per_aa, -1
        )  # [batch_size, seq_len, max_codons, hidden_dim]

        # 拼接所有特征
        combined_features = torch.cat([
            amino_embeds_expanded,
            ref_encoded_expanded,
            codon_embeds
        ], dim=-1)  # [batch_size, seq_len, max_codons, combined_dim]

        # 5. Transformer编码
        # 重塑为Transformer输入格式 [batch_size, seq_len*max_codons, combined_dim]
        combined_flat = combined_features.view(batch_size, seq_len * max_codons_per_aa, self.combined_embed_dim)
        encoded = self.transformer_encoder(combined_flat)  # [batch_size, seq_len*max_codons, combined_dim]

        # 6. 计算动作得分和状态价值
        # 动作得分（每个候选密码子的得分）
        action_scores_flat = self.action_head(encoded)  # [batch_size, seq_len*max_codons, 1]
        action_scores = action_scores_flat.view(
            batch_size, seq_len, max_codons_per_aa
        )  # [batch_size, seq_len, max_codons]

        # 状态价值（使用平均池化）
        value = self.value_head(encoded.mean(dim=1))  # [batch_size, 1]

        return action_scores, value

    def get_action_prob(self, state, requires_grad=True):
        """
        获取动作概率分布

        参数:
            state: 元组 (amino_seq, reference_features, candidate_codons_info)
            requires_grad: 是否需要梯度
        """
        amino_seq, reference_features, candidate_codons_info = state

        if not requires_grad:
            with torch.no_grad():
                action_scores, state_value = self.forward(amino_seq, reference_features, candidate_codons_info)
        else:
            action_scores, state_value = self.forward(amino_seq, reference_features, candidate_codons_info)

        # 将得分转换为概率分布
        action_probs = F.softmax(action_scores, dim=-1)

        return action_probs, state_value

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'amino_vocab_size': self.amino_embedding.num_embeddings,
                'amino_embed_dim': self.amino_embedding.embedding_dim,
                'hidden_dim': self.combined_embed_dim,
                'reference_feature_dim': self.reference_feature_dim,
                'codon_feature_dim': self.codon_feature_dim
            }
        }, path)
        print(f"✅ 模型已保存到: {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ 模型已从 {path} 加载")