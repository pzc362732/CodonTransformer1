import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
import numpy as np
import os
import sys
from rl_config_enhanced_fixed import PATH_CONFIG


class CodonMetricPredictor(nn.Module):
    def __init__(self, num_metrics=4):
        super().__init__()
        print("📥 正在初始化CodonMetricPredictor...", flush=True)

        # 加载tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                PATH_CONFIG["tokenizer_path"],
                trust_remote_code=True  # 兼容远程模型
            )
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"✅ Tokenizer加载成功：{PATH_CONFIG['tokenizer_path']}", flush=True)
        except Exception as e:
            raise RuntimeError(f"❌ Tokenizer加载失败：{str(e)}") from e

        # 加载BERT模型
        try:
            self.bert = AutoModel.from_pretrained(
                PATH_CONFIG["tokenizer_path"],
                trust_remote_code=True
            )
            print(f"✅ BERT模型加载成功：隐藏层维度={self.bert.config.hidden_size}", flush=True)
        except Exception as e:
            raise RuntimeError(f"❌ BERT模型加载失败：{str(e)}") from e

        self.hidden_dim = self.bert.config.hidden_size
        self.num_metrics = num_metrics

        # 指标预测头
        self.predict_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_metrics)
        )

        # 加载微调模型权重
        self.load_finetuned_weights()

    def load_finetuned_weights(self):
        """加载微调模型，适配不同保存格式"""
        model_path = PATH_CONFIG["finetuned_model_path"]
        print(f"📥 正在加载微调模型：{model_path}", flush=True)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 微调模型不存在！路径：{model_path}")

        try:
            # 尝试加载PyTorch模型（两种格式）
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

            # 如果是训练时保存的checkpoint（含state_dict）
            if isinstance(checkpoint, dict):
                if "state_dict" in checkpoint:
                    # 处理带"model."前缀的权重（如PyTorch Lightning保存的）
                    state_dict = checkpoint["state_dict"]
                    cleaned_state_dict = {}
                    for k, v in state_dict.items():
                        if k.startswith("model."):
                            cleaned_state_dict[k[len("model."):]] = v
                        else:
                            cleaned_state_dict[k] = v
                    self.load_state_dict(cleaned_state_dict, strict=False)
                else:
                    # 直接加载state_dict
                    self.load_state_dict(checkpoint, strict=False)
            else:
                raise ValueError(f"❌ 模型文件格式错误：{type(checkpoint)}")

            print("✅ 微调模型权重加载成功", flush=True)
        except Exception as e:
            raise RuntimeError(f"❌ 加载微调模型失败：{str(e)}") from e

    def forward(self, dna_seqs):
        inputs = self.tokenizer(
            dna_seqs, return_tensors="pt", padding="max_length",
            truncation=True, max_length=200
        )
        outputs = self.bert(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        return self.predict_head(cls_emb)

    def predict_metrics(self, dna_seq):
        """预测单个DNA序列的CAI/CSI/TAI/MFE"""
        self.eval()
        with torch.no_grad():
            inputs = self.tokenizer(
                dna_seq, return_tensors="pt", padding="max_length",
                truncation=True, max_length=200
            )
            device = next(self.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = self.bert(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :]
            pred = self.predict_head(cls_emb).cpu().numpy()[0]

            return {
                "CAI": np.clip(pred[0], 0.5, 1.0),
                "CSI": np.clip(pred[1], 0.6, 1.0),
                "TAI": np.clip(pred[2], 0.3, 0.7),
                "MFE": np.clip(pred[3], -1000, -100)
            }


# 测试模型加载（启动时验证）
if __name__ == "__main__":
    try:
        model = CodonMetricPredictor(num_metrics=4)
        test_dna = "ATGGCCCTGTGGATGCGCCTGCTGCCGCTGCTGGCCCTGGCC"
        metrics = model.predict_metrics(test_dna)
        print(f"\n📊 模型预测测试：", flush=True)
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}", flush=True)
    except Exception as e:
        print(f"❌ 模型测试失败：{str(e)}", flush=True)
        sys.exit(1)