"""
GRPO 双 GPU 训练脚本
=====================
GPU 分配方案：
  GPU 0  —— 训练模型（Llama-3.1-8B BF16）+ LoRA
  GPU 1  —— vLLM 推理服务器 + 裁判模型（4-bit）

关键环境要求：
  CUDA_VISIBLE_DEVICES=0,1
  两张 L20（各 48 GB）

用法：
  python train-grpo.py
"""

import os
import re
import sys
import gc
import inspect
import logging
import subprocess
import time
import urllib.request

# ================================================================
# ⚠️  必须在 import torch / transformers 之前设置 CUDA 可见设备
# ================================================================
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")

# NCCL / 分布式训练环境变量（单机双卡场景）
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("NCCL_P2P_DISABLE", "0")          # 允许 NVLink/PCIe 直连
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false") # 避免 tokenizer 警告

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig

# ================================================================
# 🛠️  1. 路径修复：将项目根目录加入 sys.path
# ================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# Also add the GRPO-aware directory itself so local modules are importable
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from data_prep import get_cqa_dataset
    from PhysicsStepReward import PhysicsStepReward
    from cot_pruner import CoTPruner
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# ================================================================
# ⚙️  2. 全局配置
# ================================================================
MODEL_PATH = "/ai/111/SFT-Model/SFT-Llama-3.1-8B-Instruct/Llama-3___1-8B-Instruct_Merged"
OUTPUT_DIR = "/ai/111/cot-pruner.new/cot-pruner/GRPO-aware/Llama3-grpo-physics-final"
DATA_PATH  = "/ai/111/Dataset/commonsense_qa/original_commonsense_qa/train.json"

TRAIN_DEVICE     = "cuda:0"  # GPU 0：训练
INFERENCE_DEVICE = "cuda:1"  # GPU 1：vLLM + 裁判

VLLM_HOST = "localhost"
VLLM_PORT = 8000

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(filename)s:%(lineno)d: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ================================================================
# 🔍  3. vLLM 服务器健康检查工具
# ================================================================

def wait_for_vllm_server(
    host: str = VLLM_HOST,
    port: int = VLLM_PORT,
    timeout: int = 120,
    poll_interval: float = 3.0,
) -> bool:
    """
    阻塞等待 vLLM HTTP 服务器就绪。

    Args:
        host: vLLM 监听地址。
        port: vLLM 监听端口。
        timeout: 最大等待秒数，超出则返回 False。
        poll_interval: 每次检查间隔秒数。

    Returns:
        True 表示服务器成功启动，False 表示超时失败。
    """
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout
    attempt = 0

    logger.info(f"等待 vLLM 服务器就绪（最多 {timeout}s）: {url}")
    while time.time() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    logger.info(f"✅ vLLM 服务器已就绪（第 {attempt} 次检查）")
                    return True
        except Exception:
            pass
        logger.info(f"vLLM 服务器尚未就绪，{poll_interval:.0f}s 后重试（第 {attempt} 次）...")
        time.sleep(poll_interval)

    logger.error(f"❌ vLLM 服务器在 {timeout}s 内未能就绪，请检查 GPU 1 状态及显存是否充足")
    return False


def start_vllm_server(
    model_path: str,
    gpu_id: int = 1,
    port: int = VLLM_PORT,
    gpu_memory_utilization: float = 0.55,
    dtype: str = "bfloat16",
) -> subprocess.Popen:
    """
    在独立进程中启动 vLLM OpenAI 兼容 HTTP 服务器。

    vLLM 进程通过 CUDA_VISIBLE_DEVICES 限定只使用指定 GPU，
    这样可以确保它不会抢占 GPU 0 的训练显存。

    Args:
        model_path: 要加载的模型路径。
        gpu_id: 使用的 GPU 编号（0-indexed，指物理 GPU）。
        port: 监听端口。
        gpu_memory_utilization: vLLM GPU 显存使用比例。
        dtype: 推理数据类型。

    Returns:
        已启动的 vLLM 子进程对象。
    """
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--port", str(port),
        "--dtype", dtype,
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-model-len", "4096",
        "--trust-remote-code",
    ]

    # 为子进程单独设置 CUDA_VISIBLE_DEVICES，只暴露 GPU 1
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    logger.info(f"🚀 正在 GPU {gpu_id} 上启动 vLLM 服务器（端口 {port}）...")
    logger.info(f"   命令: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc


# ================================================================
# ⚖️  4. 裁判模型（GPU 1 - 4-bit）
# ================================================================

def load_judge_model(model_path: str, device: str = INFERENCE_DEVICE) -> CoTPruner:
    """在指定设备上以 4-bit 量化加载 CoTPruner 裁判模型。"""
    print(f"正在以 4-bit 模式载入裁判模块到 {device} (节省约 10GB 显存)...")
    pruner = CoTPruner(
        model_path=model_path,
        device=device,
        fusion_alpha=0.6,
        fusion_beta=2.5,
        fusion_k=180.0,
    )
    return pruner


# ================================================================
# 🏆  5. 奖励函数
# ================================================================

def format_reward_func(completions, **kwargs):
    """格式合规性奖励：生成了步骤 + 最终答案格式则给 0.2。"""
    rewards = []
    pattern = r"Step \d+:.*Final Answer: \[?[A-E]\]?"
    for c in completions:
        rewards.append(0.2 if re.search(pattern, c, re.DOTALL) else 0.0)
    return rewards


format_reward_func.__name__ = "format_reward_func"


# ================================================================
# 🚀  6. GRPO 训练配置
# ================================================================

def build_grpo_config(vllm_port: int = VLLM_PORT) -> GRPOConfig:
    """构建双 GPU 优化的 GRPOConfig。"""
    grpo_params = inspect.signature(GRPOConfig.__init__).parameters

    config_kwargs = {
        "output_dir": OUTPUT_DIR,
        "learning_rate": 5e-7,
        "lr_scheduler_type": "cosine",
        "logging_steps": 1,
        "bf16": True,
        "num_generations": 8,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,

        # ── vLLM 配置：显式分配到 GPU 1 ──────────────────────────────
        "use_vllm": True,
        "vllm_device": INFERENCE_DEVICE,          # GPU 1 专用于 vLLM 推理
        "vllm_gpu_memory_utilization": 0.55,      # GPU 1 有 48GB，0.55 ≈ 26GB
        "vllm_server_host": VLLM_HOST,
        "vllm_server_port": vllm_port,

        "num_train_epochs": 1,
        "save_steps": 100,
        "gradient_checkpointing": True,
        "max_grad_norm": 1.0,
    }

    # 兼容不同版本的 TRL 长度参数命名
    for prompt_key in ("max_prompt_length", "prompt_max_length"):
        if prompt_key in grpo_params:
            config_kwargs[prompt_key] = 512
            break

    for completion_key in ("max_completion_length", "completion_max_length"):
        if completion_key in grpo_params:
            config_kwargs[completion_key] = 1024
            break

    # 移除当前 TRL 版本不支持的参数，避免报错
    supported_keys = set(grpo_params.keys())
    filtered_kwargs = {k: v for k, v in config_kwargs.items() if k in supported_keys}
    unsupported = set(config_kwargs) - set(filtered_kwargs)
    if unsupported:
        logger.warning(f"以下 GRPOConfig 参数在当前 TRL 版本中不支持，已跳过: {unsupported}")

    return GRPOConfig(**filtered_kwargs)


# ================================================================
# 🧠  7. 训练模型加载（GPU 0 - BF16）
# ================================================================

def load_training_model(model_path: str):
    """在 GPU 0 上以 BF16 全精度加载训练模型。"""
    print(f"正在加载训练模型到 GPU 0 (Llama-3.1-8B BF16)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},   # 显式锁定全部层到 GPU 0
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


# ================================================================
# 🏁  8. 主流程
# ================================================================

def main():
    # 显卡状态检查
    if not torch.cuda.is_available():
        logger.error("未检测到可用 GPU，训练无法进行。")
        sys.exit(1)

    gpu_count = torch.cuda.device_count()
    logger.info(f"检测到 {gpu_count} 张 GPU：")
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        free_mem = torch.cuda.mem_get_info(i)[0] / 1024 ** 3
        logger.info(f"  GPU {i}: {props.name}  总显存 {props.total_memory / 1024**3:.1f}GB  空闲 {free_mem:.1f}GB")

    if gpu_count < 2:
        logger.warning("⚠️  只检测到 1 张 GPU，建议设置 CUDA_VISIBLE_DEVICES=0,1 后重新运行。")
        logger.warning("   当前将在单 GPU 上运行（可能显存不足）。")

    # ── 4. 加载裁判模型 ─────────────────────────────────────────────
    device_for_judge = INFERENCE_DEVICE if gpu_count >= 2 else TRAIN_DEVICE
    pruner = load_judge_model(MODEL_PATH, device=device_for_judge)
    physics_reward_fn = PhysicsStepReward(pruner_instance=pruner)
    physics_reward_fn.__name__ = "physics_step_reward"

    # ── 5. vLLM 服务器启动（仅由 GRPOTrainer 内部启动，此处做前置校验）─
    # GRPOTrainer 在调用 use_vllm=True 时会自动启动内部 vLLM worker。
    # 如果需要外部独立 vLLM 服务器（如指定了 vllm_server_host），
    # 则在此处先行启动并等待就绪，防止训练开始时连接失败。
    vllm_proc = None
    vllm_server_host = os.environ.get("VLLM_SERVER_HOST", "")
    if vllm_server_host:
        vllm_port = int(os.environ.get("VLLM_SERVER_PORT", VLLM_PORT))
        gpu_id_for_vllm = 1 if gpu_count >= 2 else 0
        vllm_proc = start_vllm_server(
            model_path=MODEL_PATH,
            gpu_id=gpu_id_for_vllm,
            port=vllm_port,
        )
        if not wait_for_vllm_server(host=vllm_server_host, port=vllm_port, timeout=120):
            logger.error("vLLM 服务器启动失败，退出训练。")
            if vllm_proc:
                vllm_proc.terminate()
            sys.exit(1)

    # ── 6. 构建训练配置 ─────────────────────────────────────────────
    training_args = build_grpo_config()

    # ── 7. 加载训练模型 ─────────────────────────────────────────────
    model, tokenizer = load_training_model(MODEL_PATH)

    # ── LoRA 配置 ────────────────────────────────────────────────────
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    # ── 8. 加载数据集 ────────────────────────────────────────────────
    print("正在加载训练数据...")
    dataset = get_cqa_dataset(data_path=DATA_PATH, split_size=2000)

    # ── 9. 初始化 GRPO Trainer ───────────────────────────────────────
    print("正在初始化 GRPO 训练器...")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[physics_reward_fn, format_reward_func],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    # 清理显存碎片
    gc.collect()
    torch.cuda.empty_cache()

    print("=" * 60)
    print("🚀 GRPO 训练启动（双 GPU 分离配置）")
    print(f"   GPU 0: 训练模型（BF16 + LoRA）")
    print(f"   GPU 1: vLLM 推理服务器 + 裁判模块（4-bit）")
    print("=" * 60)

    try:
        trainer.train()
        trainer.save_model(OUTPUT_DIR)
        print(f"✅ 模型已保存到 {OUTPUT_DIR}")
    finally:
        # 清理 vLLM 子进程（如有）
        if vllm_proc and vllm_proc.poll() is None:
            logger.info("正在关闭 vLLM 服务器进程...")
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()


if __name__ == "__main__":
    main()
