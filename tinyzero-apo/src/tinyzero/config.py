from dataclasses import dataclass
from typing import Optional, Tuple
import torch

@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B"
    max_length: int = 512
    vocab_size: int = 151936
    use_flash_attention: bool = True
    
@dataclass
class TrainingConfig:
    batch_size: int = 16
    num_epochs: int = 10
    learning_rate: float = 1e-5
    beta: float = 0.1  # KL regularization coefficient
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    log_interval: int = 10
    eval_interval: int = 100
    save_interval: int = 500
    gradient_accumulation_steps: int = 1
    
@dataclass
class EnvironmentConfig:
    task: str = "countdown"  # "countdown" or "multiplication"
    max_steps: int = 20
    reward_correct: float = 1.0
    reward_incorrect: float = -1.0
    reward_step: float = -0.01
    num_train_problems: int = 1000
    num_eval_problems: int = 100
    
@dataclass
class APOConfig:
    num_samples: int = 4  # Number of samples per prompt for V* estimation
    advantage_clip: float = 5.0
    value_estimation_mode: str = "monte_carlo"
    
@dataclass
class FSDPConfig:
    use_fsdp: bool = True
    sharding_strategy: str = "FULL_SHARD"  # "FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD"
    mixed_precision: bool = True
    cpu_offload: bool = False
    limit_all_gathers: bool = True
    use_orig_params: bool = True