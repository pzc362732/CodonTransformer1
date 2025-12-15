# 指标目标（重点优化GC和MFE，放宽TAI要求）
METRIC_TARGETS = {
    "CAI_MIN": 0.88,
    "TAI_MIN": 0.60,  # 从0.70放宽到0.60
    "CSI_MIN": 0.88,
    "MFE_ABS_MIN": 680.0,
    "MFE_ABS_TARGET": 800.0,
    "MAX_RARE_CODONS": 0,  # 设置RCF=1，无稀有密码子
    "GC_TARGET_MIN": 0.55,  # 新增GC目标
    "GC_TARGET_PREFERRED": 0.60,  # 理想GC含量
    "GC_HARD_MIN": 0.50  # 硬性要求GC≥50%
}

# PPO超参数
RL_HYPERPARAMS = {
    "learning_rate": 2e-4,
    "batch_size": 8,
    "epochs": 100,  # 增加训练轮次
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_epsilon": 0.15,
    "entropy_coef": 0.05,
    "value_coef": 0.7,
    "max_grad_norm": 0.8,
    "early_stop_patience": 30  # 增加早停耐心
}

# 奖励系统（大幅提高GC和MFE权重，减少TAI惩罚）
ENHANCED_REWARD_WEIGHTS = {
    # 增量奖励系数 - 大幅提高GC和MFE权重
    "cai_increment": 0.3,
    "tai_increment": 0.2,  # 降低TAI权重
    "csi_increment": 0.3,
    "mfe_increment": 15.0,
    "gc_increment": 20.0,  # 大幅提高GC增量奖励

    # 达标奖励（大幅提高MFE和GC相关奖励）
    "cai_target_bonus": 3.0,
    "tai_target_bonus": 2.0,  # 降低TAI奖励
    "csi_target_bonus": 3.0,
    "mfe_target_bonus": 200.0,
    "gc_target_bonus": 100.0,  # 新增GC达标奖励

    # 惩罚项 - 大幅减少TAI惩罚，增加GC惩罚
    "rare_codon_penalty": -10.0,  # 加强稀有密码子惩罚
    "invalid_action_penalty": -2.0,
    "mfe_decrease_penalty": -0.5,
    "gc_low_penalty": -5.0,  # 大幅提高GC过低惩罚
    "tai_low_penalty": -0.05,  # 大幅减少TAI惩罚
    "gc_below_hard_min": -20.0,  # GC低于50%的严重惩罚

    # 基础奖励（每个有效步骤）
    "step_reward": 0.5,  # 提高基础奖励

    # 最终完成奖励
    "completion_bonus": 20.0,
    "all_targets_bonus": 1000.0,

    # MFE阶段性奖励
    "mfe_stage_300": 10.0,
    "mfe_stage_400": 20.0,
    "mfe_stage_500": 50.0,
    "mfe_stage_600": 100.0,
    "mfe_stage_700": 200.0,
    "mfe_stage_800": 400.0,

    # GC阶段性奖励
    "gc_stage_50": 50.0,  # GC达到50%奖励
    "gc_stage_55": 100.0,  # GC达到55%奖励
    "gc_stage_60": 200.0,  # GC达到60%奖励
    "gc_stage_65": 300.0,  # GC达到65%奖励
}

# 探索策略（大幅增加探索率，强GC偏置）
EXPLORATION_CONFIG = {
    "initial_exploration": 0.95,  # 大幅提高初始探索率
    "final_exploration": 0.20,  # 提高最终探索率
    "exploration_decay": 0.98,  # 降低衰减速度
    "mfe_focus_epoch": 20,  # 延长MFE重点阶段
    "gc_bias_strength": 5.0,  # 大幅提高GC偏置强度
    "early_stage_gc_bias": 8.0,  # 大幅提高早期GC偏置
    "tai_penalty_factor": 0.05,  # 大幅降低TAI惩罚因子
    "gc_penalty_factor": 1.0,  # 新增GC惩罚因子
    "rare_codon_penalty_factor": 5.0,  # 新增稀有密码子惩罚因子
    "gc_exploration_bias": 0.7  # GC探索偏置
}

# 路径配置
PATH_CONFIG = {
    "codon_table_path": r"D:\pzc\Pycharm\pzcpycharm\PythonProject\SOUREdata\wuzhong-data\MUS\Muscondonusetable.xlsx",
    "save_policy_path": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\CodonTransformer\models\ppo_enhanced_model_gc_focused.pth",
    "tokenizer_path": "adibvafa/CodonTransformer",
    "log_path": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\CodonTransformer\logs\ppo_enhanced_gc_focused_log.xlsx",
    "rnafold_path": r"D:\pzc\ViennaRNA\RNAfold.exe",
    "reference_seq_path": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\CodonTransformer\reference_sequence.txt"
}

# MFE计算配置
MFE_CONFIG = {
    "rnafold_path": PATH_CONFIG["rnafold_path"],
    "temp_fasta_path": "temp_mfe.fasta",
    "timeout": 30,
    "batch_calc_size": 50
}

# 参考序列
REFERENCE_SEQUENCE = {
    "dna": "AUGGAGCUGCUGAUCCUGAAGGCCAACGCCAUCACGACCAUCCUGACCGCCGUGACCUUCUGCUUCGCCAGCGGGCAGAACAUCACCGAGGAGUUCUACCAGUCCACCUGCUCCGCCGUGAGCAAGGGCUACCUGUCUGCCCUGAGAACCGGCUGGUACACCAGCGUGAUCACCAUCGAGCUGUCCAACAUCAAGGAGAACAAGUGCAACGGCACCGACGCCAAGGUGAAGCUGAUCAAGCAGGAGCUGGACAAGUACAAGAACGCAGUGACCGAGCUGCAGCUGCUGAUGCAGAGCACACCAGCCACCGGUAGCGGGUCCGCCAUUUGCUCCGGCGUGGCCGUGUGCAAGGUGCUGCACCUGGAGGGCGAGGUGAACAAGAUCAAGAGCGCCCUGCUCUCCACCAACAAGGCCGUGGUGAGCCUGAGCAACGGGGUGAGCGUGCUGACCUUCAAGGUGCUGGACCUGAAGAACUACAUCGACAAGCAGCUGCUGCCUAUCCUGAACAAGCAGAGCUGCAGCAUCAGCAACAUCGAGACCGUGAUCGAGUUCCAGCAGAAGAACAACCGGCUGCUGGAGAUCACCAGGGAGUUCAGCGUGAACGCAGGGGUGACCACACCCGUGUCCACCUACAUGCUGACCAACUCCGAGCUGCUGAGCCUGAUCAACGAUAUGCCCAUCACCAACGACCAGAAGAAGCUGAUGAGCAACAACGUGCAGAUCGUGCGGCAGCAGUCCUACUCCAUCAUGUGCAUCAUCAAGGAGGAGGUGCUGGCCUACGUGGUGCAGCUGCCCCUGUACGGCGUGAUCGACACCCCUUGCUGGAAGCUGCACACCAGCCCUCUGUGCACCACCAACACGAAGGAGGGCAGCAAUAUCUGCCUGACCCGGACCGACAGGGGCUGGUACUGCGACAACGCCGGCAGCGUGUCCUUCUUUCCCCAGGCCGAGACCUGCAAGGUGCAGUCCAACAGGGUGUUCUGCGACACCAUGAACUCUCGCACCCUGCCCAGCGAGGUGAACCUGUGCAACGUGGACAUCUUCAACCCCAAGUACGACUGCAAGAUCAUGACCUCCAAGACCGACGUGUCCUCUAGCGUUAUCACCUCCCUGGGCGCCAUCGUGAGCUGCUACGGCAAGACCAAGUGCACCGCCAGCAACAAGAACAGGGGCAUCAUCAAGACCUUCAGCAACGGGUGCGACUACGUGUCCAACAAGGGCGUGGACACCGUGUCCGUGGGCAACACCCUGUACUGCGUGAACAAGCAGGAGGGCAAGAGCCUGUACGUGAAGGGCGAGCCCAUCAUCAACUUCUACGACCCUCUGGUGUUCCCCAGCGACGAGUUCGACGCCAGCAUCUCCCAGGUGAACGAGAAGAUCAACCAGAGCCUGGCCUUCAUCCGCAAGAGCGACGAGCUGCUGCACAACGUGAACGCCGGCAAGAGCACCACAAACAUCAUGAUCACCACCAUCAUCAUCGTGAUAAUCGUGAUCCUGCUGUCCCUGAUCGCGUGCGGCCUGCUGCUGUAC",
    "cai": 0.9346,
    "tai": 0.7356000,
    "csi": 0.9352,
    "mfe": -570.7
}