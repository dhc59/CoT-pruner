"""
CoT Pruner - Chain of Thought Token Pruner
基于MI重要性判定 + 扰动分析验证的两层裁剪策略

Version 0.4.0

核心流程:
1. 第一层 Step级裁剪
   - MI计算: 计算每个Step与GT的互信息
   - 标准差法筛选: 选择MI高于 mean + k*std 的候选Steps
   - 扰动验证: 对候选Step进行mask，计算语义影响
   - 联合判定: MI高 AND 语义影响大 → 真正重要 → 保留
   
2. 相似度检查
   - 如果裁剪后与原文相似度 >= 阈值 → 返回Step级结果
   - 否则 → 进入第二层

3. 第二层 Token级裁剪
   - 同样的 MI + 扰动联合判定流程
"""

from .cot_pruner import CoTPruner
from .importance_analyzer import (
    StepExtractor,
    TokenLevelAnalyzer,
    StepLevelAnalyzer,
    estimate_mi_hsic,
)

__version__ = "0. 4.0"
__author__ = "Your Name"
__license__ = "MIT"

__all__ = [
    "CoTPruner",
    "StepExtractor",
    "TokenLevelAnalyzer",
    "StepLevelAnalyzer",
    "estimate_mi_hsic",
]
