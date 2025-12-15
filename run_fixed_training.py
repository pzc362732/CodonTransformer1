#!/usr/bin/env python3
"""
修正版密码子优化训练 - 主运行脚本
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from PPO_trainer_enhanced_fixed import PPOEnhancedTrainer


def main():
    print("=" * 70)
    print("🎯 修正版密码子优化训练系统")
    print("🎯 重点优化目标: |MFE| ≥ 680 (目标800)")
    print("🎯 已修复梯度问题和奖励权重")
    print("=" * 70)

    # 目标蛋白质序列
    target_protein = "MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENKCNGTDAKVKLIKQELDKYKNAVTELQLLMQSTPATGSGSAICSGVAVCKVLHLEGEVNKIKSALLSTNKAVVSLSNGVSVLTFKVLDLKNYIDKQLLPILNKQSCSISNIETVIEFQQKNNRLLEITREFSVNAGVTTPVSTYMLTNSELLSLINDMPITNDQKKLMSNNVQIVRQQSYSIMCIIKEEVLAYVVQLPLYGVIDTPCWKLHTSPLCTTNTKEGSNICLTRTDRGWYCDNAGSVSFFPQAETCKVQSNRVFCDTMNSRTLPSEVNLCNVDIFNPKYDCKIMTSKTDVSSSVITSLGAIVSCYGKTKCTASNKNRGIIKTFSNGCDYVSNKGVDTVSVGNTLYCVNKQEGKSLYVKGEPIINFYDPLVFPSDEFDASISQVNEKINQSLAFIRKSDELLHNVNAGKSTTNIMITTIIIVIIVILLSLIAVGLLLY"

    print(f"🔬 蛋白质信息:")
    print(f"   长度: {len(target_protein)} 个氨基酸")
    print()

    try:
        # 创建训练器
        trainer = PPOEnhancedTrainer(target_protein)

        # 开始训练
        best_sequences = trainer.train()

        print("\n" + "=" * 70)
        print("🎉 训练完成！", flush=True)

    except KeyboardInterrupt:
        print("\n\n⚠️  训练被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 训练失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()