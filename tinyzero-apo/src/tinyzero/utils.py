import torch
import numpy as np
import random
from typing import Dict, Any
import os

def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_kl_divergence(log_probs_p: torch.Tensor, log_probs_q: torch.Tensor) -> torch.Tensor:
    """计算KL散度 KL(p || q)"""
    return (log_probs_p - log_probs_q).mean()

def format_memory_size(size_bytes: int) -> str:
    """格式化内存大小"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"

def save_training_stats(stats: Dict[str, Any], filepath: str):
    """保存训练统计信息"""
    import json
    with open(filepath, 'w') as f:
        json.dump(stats, f, indent=2)

def load_training_stats(filepath: str) -> Dict[str, Any]:
    """加载训练统计信息"""
    import json
    with open(filepath, 'r') as f:
        return json.load(f)