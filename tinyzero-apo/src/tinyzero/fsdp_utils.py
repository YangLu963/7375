import torch
import torch.nn as nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import (
    transformer_auto_wrap_policy,
    size_based_auto_wrap_policy,
)
import functools

# 安全导入transformer层
def get_transformer_layer_class(model_name: str):
    """根据模型名称获取对应的transformer层类"""
    try:
        if "qwen2" in model_name.lower():
            from transformers.models.qwen2 import Qwen2DecoderLayer
            return Qwen2DecoderLayer
        elif "llama" in model_name.lower():
            from transformers.models.llama import LlamaDecoderLayer
            return LlamaDecoderLayer
        elif "mistral" in model_name.lower():
            from transformers.models.mistral import MistralDecoderLayer
            return MistralDecoderLayer
        else:
            # 通用回退：使用size-based包装
            return None
    except ImportError:
        print(f"警告: 无法导入 {model_name} 的特定层，使用通用包装策略")
        return None

def setup_fsdp_model(model, fsdp_config, rank=None, model_name="qwen2"):
    """设置FSDP模型"""
    
    if not fsdp_config.use_fsdp:
        return model
        
    # 定义混合精度
    if fsdp_config.mixed_precision and torch.cuda.is_available():
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    else:
        mixed_precision_policy = None
        
    # 定义CPU offload
    if fsdp_config.cpu_offload:
        cpu_offload_policy = CPUOffload(offload_params=True)
    else:
        cpu_offload_policy = None
        
    # 定义sharding策略
    if fsdp_config.sharding_strategy == "FULL_SHARD":
        sharding_strategy = ShardingStrategy.FULL_SHARD
    elif fsdp_config.sharding_strategy == "SHARD_GRAD_OP":
        sharding_strategy = ShardingStrategy.SHARD_GRAD_OP
    else:
        sharding_strategy = ShardingStrategy.NO_SHARD
        
    # 自动wrap策略
    transformer_layer_class = get_transformer_layer_class(model_name)
    if transformer_layer_class:
        auto_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={transformer_layer_class}
        )
    else:
        # 使用基于大小的包装策略
        auto_wrap_policy = functools.partial(
            size_based_auto_wrap_policy,
            min_num_params=100_000_000  # 1亿参数以上的模块进行包装
        )
    
    # 设备设置
    if rank is not None and torch.cuda.is_available():
        device_id = rank
    else:
        device_id = torch.cuda.current_device() if torch.cuda.is_available() else None
    
    # 初始化FSDP
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        cpu_offload=cpu_offload_policy,
        limit_all_gathers=fsdp_config.limit_all_gathers,
        use_orig_params=fsdp_config.use_orig_params,
        device_id=device_id,
    )
    
    return model

def fsdp_save_model(model, path):
    """保存FSDP模型"""
    if isinstance(model, FSDP):
        # FSDP模型的特殊保存逻辑
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType
        
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            state_dict = model.state_dict()
            
        if torch.distributed.get_rank() == 0:
            torch.save(state_dict, path)
            print(f"FSDP模型保存到 {path}")
    else:
        torch.save(model.state_dict(), path)
        print(f"模型保存到 {path}")

def print_fsdp_memory_usage(model, name=""):
    """打印FSDP内存使用情况"""
    if not torch.cuda.is_available():
        print(f"{name}: CUDA不可用")
        return
        
    if not isinstance(model, FSDP):
        print(f"{name}: 不是FSDP模型")
        return
        
    print(f"\n=== {name} FSDP Memory Usage ===")
    print(f"已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"最大分配: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    print(f"保留: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    # 重置最大内存统计
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()