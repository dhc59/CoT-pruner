"""
数据准备模块：加载 CommonsenseQA 数据集，并将其转换为 GRPO 训练格式。
"""

import json
import os
from typing import List, Dict, Optional

try:
    from datasets import Dataset
except ImportError:
    raise ImportError("请安装 datasets 库：pip install datasets")


# CommonsenseQA 答案选项字母
CHOICES = ["A", "B", "C", "D", "E"]

# 默认数据集路径
DEFAULT_DATA_PATH = "/ai/111/Dataset/commonsense_qa/original_commonsense_qa/train.json"


def _build_prompt(question: str, choices: List[str]) -> str:
    """将问题和选项拼装成标准 prompt。"""
    choice_lines = "\n".join(
        f"{CHOICES[i]}. {choice}" for i, choice in enumerate(choices)
    )
    return (
        f"Question: {question}\n"
        f"Choices:\n{choice_lines}\n\n"
        "Please reason step-by-step and provide the final answer.\n"
        "Format: Step 1: ... Step N: ... Final Answer: [X]"
    )


def _load_from_file(path: str, split_size: Optional[int] = None) -> List[Dict]:
    """从本地 JSON 文件加载数据。"""
    print(f"正在从本地路径加载数据: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Support three common JSON layouts:
    #   - root list:               [{"question": ...}, ...]
    #   - {"data": [{...}, ...]}
    #   - {"train": [{...}, ...]}
    items = raw if isinstance(raw, list) else raw.get("data", raw.get("train", []))

    if split_size is not None:
        items = items[:split_size]

    return items


def _parse_record(record: Dict) -> Optional[Dict]:
    """将单条原始记录解析为标准格式。"""
    # 支持多种字段命名约定
    question = record.get("question") or record.get("stem") or ""
    answer_key = (
        record.get("answerKey")
        or record.get("answer_key")
        or record.get("answer")
        or ""
    )

    # 获取选项列表
    choices_raw = (
        record.get("choices")
        or record.get("options")
        or []
    )

    if not question or not choices_raw or not answer_key:
        return None

    if isinstance(choices_raw[0], dict):
        # [{"label": "A", "text": "..."}, ...]
        choices = [c.get("text", "") for c in choices_raw]
    else:
        # ["option1", "option2", ...]
        choices = list(choices_raw)

    if len(choices) < 2:
        return None

    prompt = _build_prompt(question, choices)
    return {"prompt": prompt, "answer": answer_key.upper()}


def get_cqa_dataset(
    data_path: str = DEFAULT_DATA_PATH,
    split_size: Optional[int] = None,
) -> "Dataset":
    """
    加载 CommonsenseQA 数据集并返回 Hugging Face Dataset 对象。

    Args:
        data_path: 本地 JSON 文件路径。如果文件不存在则尝试从 Hugging Face Hub 下载。
        split_size: 限制返回的样本数量（None 表示全部）。

    Returns:
        包含 ``prompt`` 和 ``answer`` 字段的 Dataset。
    """
    records: List[Dict] = []

    if os.path.exists(data_path):
        raw_records = _load_from_file(data_path, split_size)
        for record in raw_records:
            parsed = _parse_record(record)
            if parsed:
                records.append(parsed)
    else:
        # 尝试从 Hugging Face Hub 下载
        print(f"本地文件未找到: {data_path}，尝试从 HuggingFace Hub 加载...")
        try:
            from datasets import load_dataset
            hf_dataset = load_dataset("commonsense_qa", split="train")
            if split_size is not None:
                hf_dataset = hf_dataset.select(range(min(split_size, len(hf_dataset))))
            for item in hf_dataset:
                choices = item["choices"]["text"]
                answer_key = item.get("answerKey", "")
                prompt = _build_prompt(item["question"], choices)
                records.append({"prompt": prompt, "answer": answer_key.upper()})
        except Exception as e:
            raise RuntimeError(
                f"无法加载数据集（本地路径 '{data_path}' 不存在且 HuggingFace 下载失败）: {e}"
            )

    if not records:
        raise ValueError("数据集为空，请检查数据路径和格式。")

    print(f"✅ 已加载 {len(records)} 条训练样本")
    dataset = Dataset.from_list(records)
    return dataset
