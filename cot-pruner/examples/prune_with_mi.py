#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用MI重要性判定 + 扰动验证的CoT裁剪示例
"""

import sys
sys.path.insert(0, '/root/cot-pruner')

from cot_pruner import CoTPruner
import logging

logging.basicConfig(
    level=logging. INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def main():
    print("初始化CoTPruner...")

    pruner = CoTPruner(
        model_path="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        similarity_threshold=0.6,
        step_k=0.0,
        step_impact_threshold=0.9,
        token_k=0.0,
        token_impact_threshold=0.9,
        sigma=10.0,
        device = "cuda"
    )
    
    cot_text = """
    Step-by-step Reasoning:
    1. Sammy wants to go to a place specifically because that place has people. 
    2. Evaluate each option:
       - A. race track: People may gather here, but it is a specific event location. 
       - B.  populated areas: This directly refers to places with many people.
       - C. the desert: Typically sparsely populated. 
       - D.  apartment: A single apartment may have few people. 
       - E.  roadblock: Not a normal gathering place. 
    3. Only populated areas aligns with the idea of simply going where people are.
    
    Final Answer: B
    Final Explanation: Sammy should go to populated areas because that is where many people are typically found. 
    """
    
    print("\n开始裁剪.. .\n")
    result = pruner. prune_cot(cot_text)
    
    pruner.print_result(result)
    
    return result


if __name__ == "__main__":
    main()
