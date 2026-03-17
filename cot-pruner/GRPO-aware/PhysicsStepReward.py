"""
PhysicsStepReward: 基于 CoTPruner 的逐步奖励函数。

该奖励函数通过 CoTPruner 分析模型生成的 CoT 推理链质量，
利用压缩率和语义相似度给出奖励信号。
"""

import re
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# 最终答案匹配模式
_ANSWER_PATTERN = re.compile(r"Final Answer:\s*\[?([A-E])\]?", re.IGNORECASE)
_STEP_PATTERN = re.compile(r"Step\s+\d+:", re.IGNORECASE)


def _extract_answer(text: str) -> Optional[str]:
    """从生成的文本中提取最终答案字母。"""
    m = _ANSWER_PATTERN.search(text)
    return m.group(1).upper() if m else None


def _count_steps(text: str) -> int:
    """统计推理步骤数量。"""
    return len(_STEP_PATTERN.findall(text))


class PhysicsStepReward:
    """
    基于 CoTPruner 的步骤质量奖励函数。

    奖励组成：
    - 答案正确性（+1.0）：生成的最终答案与参考答案一致时给满分。
    - 步骤精炼度（+0.0~0.5）：CoTPruner 压缩率越高，说明冗余越少，奖励越高。
    - 语义保真度（+0.0~0.5）：裁剪后语义相似度越高，奖励越高。
    """

    def __init__(self, pruner_instance=None, enable_pruner_reward: bool = True):
        """
        Args:
            pruner_instance: CoTPruner 实例，用于计算步骤质量奖励。
                             若为 None 则只基于格式和答案给出奖励。
            enable_pruner_reward: 是否启用基于 CoTPruner 的奖励项。
        """
        self.pruner = pruner_instance
        self.enable_pruner_reward = enable_pruner_reward and (pruner_instance is not None)

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        """
        计算批量奖励。

        Args:
            completions: 模型生成的文本列表。
            **kwargs: 可选，包含 ``prompts`` 和 ``answer`` 字段。

        Returns:
            每个生成文本对应的奖励值列表。
        """
        rewards = []
        reference_answers = kwargs.get("answer", [None] * len(completions))

        for i, completion in enumerate(completions):
            reward = self._score_single(completion, reference_answers[i])
            rewards.append(reward)

        return rewards

    def _score_single(self, completion: str, reference_answer: Optional[str]) -> float:
        """对单个生成文本打分。"""
        reward = 0.0

        # ── 1. 答案正确性 ──────────────────────────────────────────────
        predicted = _extract_answer(completion)
        if predicted is not None and reference_answer is not None:
            if predicted == str(reference_answer).upper():
                reward += 1.0
        elif predicted is not None:
            # 无参考答案时，只要有合法答案也给少量奖励
            reward += 0.1

        # ── 2. 步骤存在性（鼓励有推理步骤）─────────────────────────────
        if _count_steps(completion) > 0:
            reward += 0.1

        # ── 3. CoTPruner 步骤质量奖励 ──────────────────────────────────
        if self.enable_pruner_reward and len(completion.strip()) > 0:
            try:
                result = self.pruner.prune_cot(completion)
                # 压缩率奖励：压缩率越高说明冗余越少（上限 0.5）
                ratio_str = result.get("ratio", "1.0x")
                ratio = float(ratio_str.replace("x", ""))
                compression_bonus = min(0.5, (ratio - 1.0) * 0.1)
                reward += max(0.0, compression_bonus)

                # 语义保真度奖励：相似度越高越好（上限 0.5）
                similarity = result.get("similarity_score", 0.0)
                reward += min(0.5, similarity * 0.5)
            except Exception as e:
                logger.debug(f"CoTPruner 奖励计算出现异常（已忽略）: {e}")

        return reward
