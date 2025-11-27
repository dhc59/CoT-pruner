import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import List, Tuple, Dict, Optional
import re
import warnings
import logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


def distmat(X):
    if len(X.shape) == 1:
        X = X.view(-1, 1)
    r = torch.sum(X * X, 1)
    r = r.view([-1, 1])
    a = torch.mm(X, torch.transpose(X, 0, 1))
    D = r.expand_as(a) - 2 * a + torch.transpose(r, 0, 1).expand_as(a)
    D = torch.abs(D)
    return D


def sigma_estimation(X, Y):
    D = distmat(torch.cat([X, Y]))
    D = D.detach().cpu().numpy()
    Itri = np.tril_indices(D.shape[0], -1)
    Tri = D[Itri]
    med = np.median(Tri)
    if med <= 0:
        med = np.mean(Tri)
    if med < 1E-2:
        med = 1E-2
    return med


def kernelmat(X, sigma, ktype='gaussian'):
    if len(X.shape) == 1:
        X = X.view(-1, 1)
    m = int(X.size()[0])
    H = torch.eye(m) - (1.0 / m) * torch.ones([m, m])
    if ktype == "gaussian":
        Dxx = distmat(X)
        if sigma:
            variance = 2.0 * sigma * sigma * X.size()[1]
            Kx = torch.exp(-Dxx / variance).type(torch.FloatTensor)
        else:
            try:
                sx = sigma_estimation(X, X)
                Kx = torch.exp(-Dxx / (2.0 * sx * sx)).type(torch.FloatTensor)
            except RuntimeError:
                raise RuntimeError("Unstable sigma")
    elif ktype == "linear":
        Kx = torch.mm(X, X.T).type(torch.FloatTensor)
    elif ktype == 'IMQ':
        Dxx = distmat(X)
        Kx = 1 * torch.rsqrt(Dxx + 1)
    Kxc = torch.mm(Kx, H)
    return Kxc


def hsic_normalized_cca(x, y, sigma=50.0, ktype='gaussian'):
    if len(x.shape) == 1:
        x = x.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)
    m = int(x.size()[0])
    Kxc = kernelmat(x, sigma=sigma, ktype=ktype)
    Kyc = kernelmat(y, sigma=sigma, ktype=ktype)
    epsilon = 1E-5
    K_I = torch.eye(m)
    Kxc_i = torch.inverse(Kxc + epsilon * m * K_I)
    Kyc_i = torch.inverse(Kyc + epsilon * m * K_I)
    Rx = Kxc.mm(Kxc_i)
    Ry = Kyc.mm(Kyc_i)
    Pxy = torch.sum(torch.mul(Rx, Ry.t()))
    return Pxy


def estimate_mi_hsic(x, y, ktype='gaussian', sigma=50.0):
    return hsic_normalized_cca(x, y, ktype=ktype, sigma=sigma)


class StepExtractor:
    def __init__(self, method: str = "hybrid"):
        self.method = method
        self.keywords = [
            "Therefore", "Thus", "Hence", "So", "Consequently",
            "Meanwhile", "However", "But", "On the other hand",
            "Furthermore", "Moreover", "Additionally",
            "First", "Second", "Third", "Next", "Finally",
            "Wait", "Let me", "Hmm", "Actually", "Indeed",
            "Step", "step"
        ]

    def extract_steps(self, cot_text: str) -> List[Dict]:
        if self.method == "sentence":
            return self._extract_steps_sentence(cot_text)
        elif self.method == "numbered":
            return self._extract_steps_numbered(cot_text)
        elif self.method == "keyword":
            return self._extract_steps_keyword(cot_text)
        elif self.method == "hybrid":
            return self._extract_steps_hybrid(cot_text)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _extract_steps_sentence(self, cot_text: str) -> List[Dict]:
        sentences = re.split(r'(?<=[.!?])\s+', cot_text.strip())
        steps = []
        char_start = 0
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            char_start = cot_text.find(sentence, char_start)
            char_end = char_start + len(sentence)
            steps.append({
                'id': i,
                'text': sentence,
                'char_start': char_start,
                'char_end': char_end,
                'type': 'sentence'
            })
            char_start = char_end
        return steps

    def _extract_steps_numbered(self, cot_text: str) -> List[Dict]:
        pattern = r'(?:^|\n)(?:Step\s+)?(\d+)\.\s*'
        steps = []
        matches = list(re.finditer(pattern, cot_text, re.MULTILINE))
        if not matches:
            return self._extract_steps_sentence(cot_text)
        for idx, match in enumerate(matches):
            step_start = match.end()
            step_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cot_text)
            text = cot_text[step_start:step_end].strip()
            if text:
                steps.append({
                    'id': int(match.group(1)),
                    'text': text,
                    'char_start': step_start,
                    'char_end': step_end,
                    'type': 'numbered'
                })
        return steps if steps else self._extract_steps_sentence(cot_text)

    def _extract_steps_keyword(self, cot_text: str) -> List[Dict]:
        steps = []
        keywords_pattern = '|'.join(self.keywords)
        pattern = rf'\b({keywords_pattern})\b'
        matches = list(re.finditer(pattern, cot_text, re.IGNORECASE))
        if not matches:
            return self._extract_steps_sentence(cot_text)
        current_step_start = 0
        current_step_id = 0
        for idx, match in enumerate(matches):
            sentence_end = cot_text.find('. ', match.end())
            if sentence_end == -1:
                sentence_end = len(cot_text)
            else:
                sentence_end += 1
            step_text = cot_text[current_step_start:sentence_end].strip()
            step_end = sentence_end
            if step_text and len(step_text) > 5:
                steps.append({
                    'id': current_step_id,
                    'text': step_text,
                    'char_start': current_step_start,
                    'char_end': step_end,
                    'keyword': match.group(1),
                    'type': 'keyword'
                })
                current_step_id += 1
            current_step_start = step_end
        if current_step_start < len(cot_text):
            final_text = cot_text[current_step_start:].strip()
            if final_text and len(final_text) > 5:
                steps.append({
                    'id': current_step_id,
                    'text': final_text,
                    'char_start': current_step_start,
                    'char_end': len(cot_text),
                    'type': 'keyword'
                })
        return steps if steps else self._extract_steps_sentence(cot_text)

    def _extract_steps_hybrid(self, cot_text: str) -> List[Dict]:
        steps = self._extract_steps_numbered(cot_text)
        if len(steps) <= 1:
            steps = self._extract_steps_keyword(cot_text)
        if len(steps) <= 1:
            steps = self._extract_steps_sentence(cot_text)
        return steps


class TokenLevelAnalyzer:
    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.device = device
        self.model = model
        self.tokenizer = tokenizer
        self.mask_token = "<X>"

    def extract_activations(self, text: str, layer_idx: int = -1) -> torch.Tensor:
        activations = []
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            num_layers = len(self.model.model.layers)
            if layer_idx < 0:
                layer_idx = num_layers + layer_idx
            target_layer = self.model.model.layers[layer_idx]
        else:
            return self._extract_activations_fallback(text)

        def hook_fn(module, input, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            for token_idx in range(hidden_states.shape[1]):
                activations.append(hidden_states[0, token_idx].detach().cpu())

        handle = target_layer.register_forward_hook(hook_fn)
        try:
            input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                _ = self.model(input_ids)
        finally:
            handle.remove()
        if activations:
            return torch.stack(activations)
        return None

    def _extract_activations_fallback(self, text: str) -> torch.Tensor:
        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids, output_hidden_states=True)
        return outputs.hidden_states[-1][0].cpu()

    def _get_embedding(self, text: str) -> torch.Tensor:
        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids, output_hidden_states=True, return_dict=True)
        return outputs.hidden_states[-1][0, -1, :].cpu()

    def calculate_mi_scores(self, cot_text: str, gt_text: str, layer_idx: int = -1, sigma: float = 50.0):
        logger.info("提取CoT激活值...")
        cot_activations = self.extract_activations(cot_text, layer_idx)
        logger.info("提取Ground Truth激活值...")
        gt_activations = self.extract_activations(gt_text, layer_idx)
        if cot_activations is None or gt_activations is None:
            logger.error("激活值提取失败")
            return [], [], []
        gt_rep = gt_activations[-1]
        logger.info(f"计算{len(cot_activations)}个tokens的MI值...")
        mi_scores = []
        for token_idx in tqdm(range(len(cot_activations)), desc="计算Token MI值"):
            token_rep = cot_activations[token_idx]
            mi_value = estimate_mi_hsic(token_rep.unsqueeze(0), gt_rep.unsqueeze(0), ktype='gaussian', sigma=sigma)
            mi_scores.append(mi_value.item())
        input_ids = self.tokenizer.encode(cot_text, return_tensors="pt")
        token_list = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        token_ids = input_ids[0].tolist()
        return mi_scores, token_list, token_ids

    def select_candidate_tokens(self, mi_scores: List[float], token_list: List[str], k: float = 1.0):
        if not mi_scores:
            return list(range(len(token_list))), 0.0
        scores = np.array(mi_scores)
        mean = np.mean(scores)
        std = np.std(scores)
        threshold = mean + k * std
        candidate_indices = np.where(scores >= threshold)[0].tolist()
        if len(candidate_indices) < len(token_list) * 0.3:
            logger.warning(f"使用k={k}选中tokens过少，自动调整为k={k * 0.5}")
            threshold = mean + k * 0.5 * std
            candidate_indices = np.where(scores >= threshold)[0].tolist()
        logger.info(f"MI筛选候选: {len(candidate_indices)}/{len(token_list)}, 阈值={threshold:.4f}")
        return sorted(candidate_indices), threshold

    def calculate_semantic_impact(self, original_cot: str, token_to_mask: str) -> float:
        original_embedding = self._get_embedding(original_cot)
        masked_cot = original_cot.replace(token_to_mask, self.mask_token, 1)
        masked_embedding = self._get_embedding(masked_cot)
        similarity = F.cosine_similarity(original_embedding.unsqueeze(0), masked_embedding.unsqueeze(0)).item()
        return similarity

    def verify_and_filter_tokens(self, original_cot: str, candidate_indices: List[int], token_list: List[str],
                                 mi_scores: List[float], impact_threshold: float = 0.95):
        logger.info("扰动分析验证tokens...")
        truly_important_indices = []
        truly_important_tokens = []
        truly_important_mi_scores = []
        semantic_impacts = []
        filtered_out_indices = []
        for idx in tqdm(candidate_indices, desc="验证Token"):
            token_text = token_list[idx]
            mi_score = mi_scores[idx]
            try:
                similarity_after_removal = self.calculate_semantic_impact(original_cot, token_text)
                semantic_impacts.append(similarity_after_removal)
                if similarity_after_removal < impact_threshold:
                    truly_important_indices.append(idx)
                    truly_important_tokens.append(token_text)
                    truly_important_mi_scores.append(mi_score)
                else:
                    filtered_out_indices.append(idx)
            except Exception as e:
                truly_important_indices.append(idx)
                truly_important_tokens.append(token_text)
                truly_important_mi_scores.append(mi_score)
        correlation = 0.0
        if len(semantic_impacts) > 1:
            all_mi = [mi_scores[i] for i in candidate_indices[:len(semantic_impacts)]]
            inverted_impacts = [1 - imp for imp in semantic_impacts]
            if len(all_mi) > 1:
                correlation = np.corrcoef(all_mi, inverted_impacts)[0, 1]
        logger.info(f"验证完成: {len(candidate_indices)} -> {len(truly_important_indices)}")
        return {
            'truly_important_indices': truly_important_indices,
            'truly_important_tokens': truly_important_tokens,
            'mi_scores': np.array(truly_important_mi_scores) if truly_important_mi_scores else np.array([]),
            'semantic_impacts': np.array(semantic_impacts) if semantic_impacts else np.array([]),
            'correlation': correlation,
            'filtered_out_indices': filtered_out_indices,
            'num_candidates': len(candidate_indices),
            'num_confirmed': len(truly_important_indices),
            'num_filtered': len(filtered_out_indices),
        }

    def prune_by_importance(self, cot_text: str, gt_text: str, k: float = 1.0, layer_idx: int = -1, sigma: float = 50.0,
                            impact_threshold: float = 0.95):
        mi_scores, token_list, token_ids = self.calculate_mi_scores(cot_text, gt_text, layer_idx, sigma)
        if not mi_scores:
            return cot_text, {'error': '无法计算MI分数'}
        candidate_indices, mi_threshold = self.select_candidate_tokens(mi_scores, token_list, k)
        verification = self.verify_and_filter_tokens(cot_text, candidate_indices, token_list, mi_scores,
                                                     impact_threshold)
        final_indices = verification['truly_important_indices']
        if final_indices:
            final_token_ids = [token_ids[i] for i in sorted(final_indices)]
            pruned_text = self.tokenizer.decode(final_token_ids, skip_special_tokens=True)
            pruned_text = ' '.join(pruned_text.split())
        else:
            pruned_text = cot_text
        details = {
            'total_tokens': len(token_list),
            'candidate_tokens': len(candidate_indices),
            'confirmed_tokens': len(final_indices),
            'filtered_tokens': verification['num_filtered'],
            'kept_tokens': len(final_indices),
            'removed_tokens': len(token_list) - len(final_indices),
            'mi_threshold': mi_threshold,
            'impact_threshold': impact_threshold,
            'mi_scores': mi_scores,
            'candidate_indices': candidate_indices,
            'final_indices': final_indices,
            'verification': verification,
            'statistics': {
                'mean_mi': float(np.mean(mi_scores)),
                'std_mi': float(np.std(mi_scores)),
                'min_mi': float(np.min(mi_scores)),
                'max_mi': float(np.max(mi_scores)),
                'correlation': verification['correlation'],
            }
        }
        return pruned_text, details


class StepLevelAnalyzer:
    def __init__(self, model, tokenizer, device: str = "cuda", step_method: str = "hybrid"):
        self.device = device
        self.model = model
        self.tokenizer = tokenizer
        self.step_method = step_method
        self.step_extractor = StepExtractor(method=step_method)
        self.mask_token = "<X>"

    def extract_step_activation(self, step_text: str, layer_idx: int = -1) -> torch.Tensor:
        activations = []
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            num_layers = len(self.model.model.layers)
            if layer_idx < 0:
                layer_idx = num_layers + layer_idx
            target_layer = self.model.model.layers[layer_idx]
        else:
            return self._extract_activation_fallback(step_text)

        def hook_fn(module, input, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            for token_idx in range(hidden_states.shape[1]):
                activations.append(hidden_states[0, token_idx].detach().cpu())

        handle = target_layer.register_forward_hook(hook_fn)
        try:
            input_ids = self.tokenizer.encode(step_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                _ = self.model(input_ids)
        finally:
            handle.remove()
        if activations:
            return torch.stack(activations)
        return None

    def _extract_activation_fallback(self, text: str) -> torch.Tensor:
        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids, output_hidden_states=True)
        return outputs.hidden_states[-1][0].cpu()

    def _get_embedding(self, text: str) -> torch.Tensor:
        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids, output_hidden_states=True, return_dict=True)
        return outputs.hidden_states[-1][0, -1, :].cpu()

    def aggregate_activation(self, activation: torch.Tensor, method: str = "mean") -> torch.Tensor:
        if activation is None:
            return None
        if method == "mean":
            return torch.mean(activation, dim=0)
        elif method == "max":
            return torch.max(activation, dim=0)[0]
        elif method == "last":
            return activation[-1]
        elif method == "first":
            return activation[0]
        else:
            return torch.mean(activation, dim=0)

    def calculate_mi_scores(self, cot_text: str, gt_text: str, layer_idx: int = -1, aggregation: str = "mean",
                            sigma: float = 50.0):
        logger.info(f"使用'{self.step_method}'方法提取步骤...")
        steps = self.step_extractor.extract_steps(cot_text)
        logger.info(f"提取到{len(steps)}个步骤")
        if not steps:
            return [], []
        logger.info("提取Ground Truth激活值...")
        gt_activation = self.extract_step_activation(gt_text, layer_idx)
        if gt_activation is None:
            logger.error("GT激活值提取失败")
            return [], steps
        gt_rep = self.aggregate_activation(gt_activation, aggregation)
        logger.info(f"计算{len(steps)}个步骤的MI值...")
        step_mi_scores = []
        for step in tqdm(steps, desc="计算Step MI值"):
            step_activation = self.extract_step_activation(step['text'], layer_idx)
            if step_activation is None:
                step_mi_scores.append(0.0)
                continue
            step_rep = self.aggregate_activation(step_activation, aggregation)
            mi_value = estimate_mi_hsic(step_rep.unsqueeze(0), gt_rep.unsqueeze(0), ktype='gaussian', sigma=sigma)
            step_mi_scores.append(mi_value.item())
        return step_mi_scores, steps

    def select_candidate_steps(self, step_mi_scores: List[float], steps: List[Dict], k: float = 1.0):
        if not step_mi_scores:
            return list(range(len(steps))), 0.0
        scores = np.array(step_mi_scores)
        mean = np.mean(scores)
        std = np.std(scores)
        threshold = mean + k * std
        candidate_indices = np.where(scores >= threshold)[0].tolist()
        if len(candidate_indices) < max(1, len(steps) * 0.3):
            logger.warning(f"使用k={k}选中steps过少，自动调整")
            threshold = mean + k * 0.5 * std
            candidate_indices = np.where(scores >= threshold)[0].tolist()
        logger.info(f"MI筛选候选: {len(candidate_indices)}/{len(steps)}, 阈值={threshold:.4f}")
        return sorted(candidate_indices), threshold

    def calculate_semantic_impact(self, original_cot: str, step: Dict) -> float:
        original_embedding = self._get_embedding(original_cot)
        masked_cot = original_cot.replace(step['text'], self.mask_token, 1)
        masked_embedding = self._get_embedding(masked_cot)
        similarity = F.cosine_similarity(original_embedding.unsqueeze(0), masked_embedding.unsqueeze(0)).item()
        return similarity

    def verify_and_filter_steps(self, original_cot: str, candidate_indices: List[int], steps: List[Dict],
                                step_mi_scores: List[float], impact_threshold: float = 0.95):
        logger.info("扰动分析验证steps...")
        truly_important_indices = []
        truly_important_steps = []
        truly_important_mi_scores = []
        semantic_impacts = []
        filtered_out_indices = []
        for idx in tqdm(candidate_indices, desc="验证Step"):
            step = steps[idx]
            mi_score = step_mi_scores[idx]
            try:
                similarity_after_removal = self.calculate_semantic_impact(original_cot, step)
                semantic_impacts.append(similarity_after_removal)
                if similarity_after_removal < impact_threshold:
                    truly_important_indices.append(idx)
                    truly_important_steps.append(step)
                    truly_important_mi_scores.append(mi_score)
                else:
                    filtered_out_indices.append(idx)
            except Exception as e:
                truly_important_indices.append(idx)
                truly_important_steps.append(step)
                truly_important_mi_scores.append(mi_score)
        correlation = 0.0
        if len(semantic_impacts) > 1:
            all_mi = [step_mi_scores[i] for i in candidate_indices[:len(semantic_impacts)]]
            inverted_impacts = [1 - imp for imp in semantic_impacts]
            if len(all_mi) > 1:
                correlation = np.corrcoef(all_mi, inverted_impacts)[0, 1]
        logger.info(f"验证完成: {len(candidate_indices)} -> {len(truly_important_indices)}")
        return {
            'truly_important_indices': truly_important_indices,
            'truly_important_steps': truly_important_steps,
            'mi_scores': np.array(truly_important_mi_scores) if truly_important_mi_scores else np.array([]),
            'semantic_impacts': np.array(semantic_impacts) if semantic_impacts else np.array([]),
            'correlation': correlation,
            'filtered_out_indices': filtered_out_indices,
            'num_candidates': len(candidate_indices),
            'num_confirmed': len(truly_important_indices),
            'num_filtered': len(filtered_out_indices),
        }

    def prune_by_importance(self, cot_text: str, gt_text: str, k: float = 1.0, layer_idx: int = -1,
                            aggregation: str = "mean", sigma: float = 50.0, impact_threshold: float = 0.95):
        step_mi_scores, steps = self.calculate_mi_scores(cot_text, gt_text, layer_idx, aggregation, sigma)
        if not steps:
            return cot_text, {'error': '无法提取步骤'}
        if not step_mi_scores:
            return cot_text, {'error': '无法计算MI分数'}
        candidate_indices, mi_threshold = self.select_candidate_steps(step_mi_scores, steps, k)
        verification = self.verify_and_filter_steps(cot_text, candidate_indices, steps, step_mi_scores,
                                                    impact_threshold)
        final_indices = verification['truly_important_indices']
        if final_indices:
            final_steps = [steps[i] for i in sorted(final_indices)]
            pruned_text = ' '.join([step['text'] for step in final_steps])
        else:
            pruned_text = cot_text
        details = {
            'total_steps': len(steps),
            'candidate_steps': len(candidate_indices),
            'confirmed_steps': len(final_indices),
            'filtered_steps': verification['num_filtered'],
            'kept_steps': len(final_indices),
            'removed_steps': len(steps) - len(final_indices),
            'mi_threshold': mi_threshold,
            'impact_threshold': impact_threshold,
            'mi_scores': step_mi_scores,
            'steps': steps,
            'candidate_indices': candidate_indices,
            'final_indices': final_indices,
            'verification': verification,
            'statistics': {
                'mean_mi': float(np.mean(step_mi_scores)),
                'std_mi': float(np.std(step_mi_scores)),
                'min_mi': float(np.min(step_mi_scores)),
                'max_mi': float(np.max(step_mi_scores)),
                'correlation': verification['correlation'],
            }
        }
        return pruned_text, details