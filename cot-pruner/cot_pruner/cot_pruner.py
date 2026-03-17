# cot_pruner/cot_pruner.py
# 基于MI重要性判定 + 扰动验证的两层裁剪器

from typing import Dict, List, Optional
import logging
import torch
import torch.nn.functional as F
import numpy as np
import re

logger = logging.getLogger(__name__)


class CoTPruner:
    """
    Chain of Thought Token 裁剪器 - 基于MI重要性 + 扰动验证联合判定
    
    流程：
    1.第一层：Step级（MI计算 + 扰动验证 → 确定真正重要Step → 裁剪）
    2.检查相似度
    3. 如果满足 → 返回Step级结果
    4.  如果不满足 → 第二层：Token级（MI计算 + 扰动验证 → 确定真正重要Token → 裁剪）
    """
    
    def __init__(
        self,
        model_path: str,
        similarity_threshold: float = 0.8,
        step_k: float = 1.0,
        token_k: float = 0.5,
        step_impact_threshold: float = 0.95,
        token_impact_threshold: float = 0.95,
        layer_idx: int = -1,
        sigma: float = 50.,
        step_method: str = "hybrid",
        aggregation: str = "mean",
        device: str = "cuda",
        enable_logging: bool = True,
        **kwargs,
    ):
        """
        初始化CoT裁剪器
        
        Args:
            model_path: 模型路径（必需，用于MI计算和扰动验证）
            similarity_threshold: 语义相似度阈值（决定是否需要第二层裁剪）
            step_k: Step级MI选择的标准差倍数
            token_k: Token级MI选择的标准差倍数
            step_impact_threshold: Step级扰动验证的语义影响阈值
            token_impact_threshold: Token级扰动验证的语义影响阈值
            layer_idx: 提取激活的模型层索引（-1表示最后一层）
            sigma: HSIC核函数的sigma参数
            step_method: 步骤提取方法 (sentence/numbered/keyword/hybrid)
            aggregation: 步骤激活聚合方法 (mean/max/last/first)
            device: 计算设备（例如 "cuda:0"、"cuda:1"、"cpu"）
            enable_logging: 是否启用日志
            **kwargs: 接受并忽略扩展参数（如 fusion_alpha、fusion_beta、fusion_k），
                      以便与使用扩展配置的调用代码保持兼容。
        """
        self.model_path = model_path
        self.similarity_threshold = similarity_threshold
        self. step_k = step_k
        self.token_k = token_k
        self.step_impact_threshold = step_impact_threshold
        self.token_impact_threshold = token_impact_threshold
        self.layer_idx = layer_idx
        self.sigma = sigma
        self. step_method = step_method
        self.aggregation = aggregation
        self. device = device
        self.enable_logging = enable_logging
        
        # 初始化模型和分析器
        self._init_model_and_analyzers(model_path)
        
        if enable_logging:
            logger.info(f"CoTPruner 初始化完成")
            logger.info(f"  - 相似度阈值: {similarity_threshold}")
            logger.info(f"  - Step级: k={step_k}, impact_threshold={step_impact_threshold}")
            logger.info(f"  - Token级: k={token_k}, impact_threshold={token_impact_threshold}")
    
    def _init_model_and_analyzers(self, model_path: str):
        """初始化模型和分析器"""
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from . importance_analyzer import StepLevelAnalyzer, TokenLevelAnalyzer
        
        logger.info(f"加载模型: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        # Determine the device index for device_map when using a specific CUDA device
        if self.device.startswith("cuda:"):
            device_index = int(self.device.split(":")[1])
            load_device_map = {"": device_index}
        elif self.device == "cuda":
            load_device_map = {"": 0}
        else:
            load_device_map = {"": self.device}

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map=load_device_map,
            torch_dtype=torch.float16
        )
        self.model.eval()
        
        # 初始化分析器
        self.step_analyzer = StepLevelAnalyzer(
            self.model, self.tokenizer, self.device, self.step_method
        )
        self.token_analyzer = TokenLevelAnalyzer(
            self.model, self. tokenizer, self. device
        )
        
        logger.info("✓ 模型和分析器初始化成功")
    
    def extract_gt_from_cot(self, cot_text: str) -> str:
        """从CoT中提取Ground Truth"""
        final_answer_match = re.search(r'Final Answer:\s*([A-E])\n', cot_text)
        final_explanation_match = re.search(r'Final Explanation:\s*(. +?)(?:\n|$)', cot_text)
        
        if final_answer_match and final_explanation_match:
            answer = final_answer_match.group(1)
            explanation = final_explanation_match. group(1)
            gt = f"Final Answer: {answer}\nFinal Explanation: {explanation}"
        elif final_answer_match:
            gt = f"Final Answer: {final_answer_match.group(1)}"
        else:
            lines = cot_text.strip().split('\n')
            gt = lines[-1] if lines else cot_text
        
        return gt
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """计算语义相似度"""
        input_ids1 = self.tokenizer. encode(text1, return_tensors="pt").to(self.device)
        input_ids2 = self.tokenizer. encode(text2, return_tensors="pt").to(self.device)
        
        with torch. no_grad():
            outputs1 = self.model(input_ids1, output_hidden_states=True)
            outputs2 = self.model(input_ids2, output_hidden_states=True)
        
        emb1 = outputs1.hidden_states[-1][0, -1, :]. cpu()
        emb2 = outputs2.hidden_states[-1][0, -1, :]. cpu()
        
        similarity = F. cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)). item()
        
        return similarity
    
    def prune_cot(
        self,
        cot_text: str,
        gt_text: Optional[str] = None,
    ) -> Dict:
        """
        两层策略裁剪（MI + 扰动联合判定）
        
        Args:
            cot_text: 原始CoT文本
            gt_text: Ground Truth文本（可选，不提供则自动提取）
        
        Returns:
            包含压缩结果的字典
        """
        origin_tokens = len(cot_text.split())
        
        # 自动提取GT
        if gt_text is None:
            gt_text = self.extract_gt_from_cot(cot_text)
        
        if self.enable_logging:
            logger.info("=" * 70)
            logger. info("开始CoT裁剪")
            logger.info("=" * 70)
            logger.info(f"原始tokens: {origin_tokens}")
            logger. info(f"GT: {gt_text[:100]}...")
        
        # ═══════════════════════════════════════════════════════════════
        # 第一层：Step级（MI + 扰动联合判定）
        # ═══════════════════════════════════════════════════════════════
        
        if self.enable_logging:
            logger.info("")
            logger.info("=" * 70)
            logger.info("第一层：Step级裁剪（MI + 扰动联合判定）")
            logger. info("=" * 70)
        
        step_pruned, step_details = self.step_analyzer. prune_by_importance(
            cot_text, gt_text,
            k=self.step_k,
            layer_idx=self. layer_idx,
            aggregation=self.aggregation,
            sigma=self. sigma,
            impact_threshold=self. step_impact_threshold
        )
        
        step_tokens = len(step_pruned.split())
        
        if self.enable_logging:
            logger. info(f"Step级裁剪结果: {origin_tokens} → {step_tokens} tokens")
            logger.info(f"  - 总步骤: {step_details. get('total_steps', 'N/A')}")
            logger.info(f"  - 候选步骤: {step_details.get('candidate_steps', 'N/A')}")
            logger.info(f"  - 确认重要: {step_details. get('confirmed_steps', 'N/A')}")
            logger.info(f"  - 过滤掉: {step_details. get('filtered_steps', 'N/A')}")
            if step_details.get('verification'):
                logger. info(f"  - MI-影响相关系数: {step_details['verification']['correlation']:.4f}")
        
        # ═══════════════════════════════════════════════════════════════
        # 检查相似度
        # ═══════════════════════════════════════════════════════════════
        
        similarity_score = self._calculate_similarity(cot_text, step_pruned)
        
        if self.enable_logging:
            logger.info("")
            logger.info(f"相似度检查: {similarity_score:.4f} (阈值: {self.similarity_threshold})")
        
        if similarity_score >= self.similarity_threshold:
            # 满足阈值，返回Step级结果
            final_cot = step_pruned
            strategy_used = "step_level"
            threshold_met = True
            token_details = None
            
            if self. enable_logging:
                logger.info("✓ 相似度满足阈值，使用Step级裁剪结果")
        else:
            # ═══════════════════════════════════════════════════════════
            # 第二层：Token级（MI + 扰动联合判定）
            # ═══════════════════════════════════════════════════════════
            
            if self.enable_logging:
                logger.info("")
                logger.info("=" * 70)
                logger. info("第二层：Token级裁剪（MI + 扰动联合判定）")
                logger. info("=" * 70)
                logger.info(f"相似度 {similarity_score:.4f} < 阈值 {self.similarity_threshold}，启用Token级裁剪")
            
            token_pruned, token_details = self.token_analyzer.prune_by_importance(
                cot_text, gt_text,
                k=self.token_k,
                layer_idx=self.layer_idx,
                sigma=self.sigma,
                impact_threshold=self.token_impact_threshold
            )
            
            final_cot = token_pruned
            strategy_used = "token_level"
            threshold_met = False
            
            if self.enable_logging:
                token_count = len(token_pruned.split())
                logger.info(f"Token级裁剪结果: {origin_tokens} → {token_count} tokens")
                logger.info(f"  - 总tokens: {token_details.get('total_tokens', 'N/A')}")
                logger.info(f"  - 候选tokens: {token_details.get('candidate_tokens', 'N/A')}")
                logger.info(f"  - 确认重要: {token_details. get('confirmed_tokens', 'N/A')}")
                logger.info(f"  - 过滤掉: {token_details. get('filtered_tokens', 'N/A')}")
                if token_details. get('verification'):
                    logger.info(f"  - MI-影响相关系数: {token_details['verification']['correlation']:.4f}")
        
        # ═══════════════════════════════════════════════════════════════
        # 构建结果
        # ═══════════════════════════════════════════════════════════════
        
        compressed_tokens = len(final_cot.split())
        compression_ratio = origin_tokens / compressed_tokens if compressed_tokens > 0 else 0
        
        result = {
            'compressed_cot': final_cot,
            'origin_tokens': origin_tokens,
            'compressed_tokens': compressed_tokens,
            'ratio': f"{compression_ratio:.1f}x",
            'strategy_used': strategy_used,
            'similarity_score': similarity_score,
            'similarity_threshold_met': threshold_met,
            'step_details': step_details,
            'token_details': token_details,
            'config': {
                'similarity_threshold': self.similarity_threshold,
                'step_k': self.step_k,
                'token_k': self.token_k,
                'step_impact_threshold': self.step_impact_threshold,
                'token_impact_threshold': self.token_impact_threshold,
                'layer_idx': self.layer_idx,
                'sigma': self. sigma,
            }
        }
        
        if self.enable_logging:
            logger.info("")
            logger. info("=" * 70)
            logger.info("裁剪完成")
            logger.info("=" * 70)
            logger.info(f"最终策略: {strategy_used}")
            logger.info(f"压缩率: {result['ratio']}")
            logger.info(f"相似度: {similarity_score:.4f}")
            status = "✓" if threshold_met else "✗ (使用Token级)"
            logger.info(f"阈值满足: {status}")
        
        return result
    
    def batch_prune_cot(
        self,
        cot_texts: List[str],
        gt_texts: Optional[List[str]] = None
    ) -> List[Dict]:
        """批量处理多个CoT文本"""
        from tqdm import tqdm
        
        results = []
        
        for idx, cot_text in enumerate(tqdm(cot_texts, desc="批量裁剪")):
            gt_text = gt_texts[idx] if gt_texts else None
            result = self.prune_cot(cot_text, gt_text)
            results.append(result)
        
        # 统计信息
        step_count = sum(1 for r in results if r['strategy_used'] == 'step_level')
        token_count = sum(1 for r in results if r['strategy_used'] == 'token_level')
        avg_ratio = np.mean([float(r['ratio']. replace('x', '')) for r in results])
        avg_similarity = np. mean([r['similarity_score'] for r in results])
        
        logger.info("")
        logger.info("=" * 70)
        logger. info("批量处理完成")
        logger.info("=" * 70)
        logger.info(f"总样本: {len(results)}")
        logger.info(f"Step级裁剪: {step_count} ({step_count/len(results):.1%})")
        logger.info(f"Token级裁剪: {token_count} ({token_count/len(results):.1%})")
        logger.info(f"平均压缩率: {avg_ratio:.1f}x")
        logger.info(f"平均相似度: {avg_similarity:.4f}")
        
        return results
    
    def print_result(self, result: Dict) -> None:
        """打印单个裁剪结果"""
        print("\n" + "=" * 70)
        print("裁剪结果")
        print("=" * 70)
        
        print(f"\n策略: {result['strategy_used']}")
        print(f"压缩: {result['origin_tokens']} → {result['compressed_tokens']} tokens ({result['ratio']})")
        print(f"相似度: {result['similarity_score']:.4f}")
        print(f"阈值满足: {'✓' if result['similarity_threshold_met'] else '✗'}")
        
        # Step级详情
        if result['step_details'] and 'error' not in result['step_details']:
            step = result['step_details']
            print(f"\n[Step级详情]")
            print(f"  总步骤: {step. get('total_steps', 'N/A')}")
            print(f"  候选步骤: {step.get('candidate_steps', 'N/A')}")
            print(f"  确认重要: {step.get('confirmed_steps', 'N/A')}")
            print(f"  过滤掉: {step.get('filtered_steps', 'N/A')}")
            if step.get('verification'):
                print(f"  MI-影响相关系数: {step['verification']['correlation']:.4f}")
        
        # Token级详情
        if result['token_details'] and 'error' not in result['token_details']:
            token = result['token_details']
            print(f"\n[Token级详情]")
            print(f"  总tokens: {token.get('total_tokens', 'N/A')}")
            print(f"  候选tokens: {token.get('candidate_tokens', 'N/A')}")
            print(f"  确认重要: {token.get('confirmed_tokens', 'N/A')}")
            print(f"  过滤掉: {token. get('filtered_tokens', 'N/A')}")
            if token.get('verification'):
                print(f"  MI-影响相关系数: {token['verification']['correlation']:.4f}")
        
        print(f"\n[压缩后CoT]")
        compressed = result['compressed_cot']
        print(compressed[:500] + "..." if len(compressed) > 500 else compressed)
        print("=" * 70)
