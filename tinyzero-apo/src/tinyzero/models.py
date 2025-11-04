import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from typing import Optional, Tuple, List
import warnings

class PolicyModel(nn.Module):
    """策略模型"""
    
    def __init__(self, config, use_fsdp=False):
        super().__init__()
        self.config = config
        self.use_fsdp = use_fsdp
        
        # 加载配置
        model_config = AutoConfig.from_pretrained(config.model_name)
        
        # 初始化模型
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16 if use_fsdp else torch.float16,
            device_map=None if use_fsdp else "auto",
            trust_remote_code=True
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        return self.model(input_ids, attention_mask=attention_mask)
    
    def get_log_probs(self, input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        """计算生成序列的对数概率"""
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits
            
            # 获取对应位置的logits
            shifted_logits = logits[:, :-1, :]  # 移除最后一个logit
            shifted_ids = generated_ids[:, 1:]  # 移除第一个token
            
            # 计算对数概率
            log_probs = F.log_softmax(shifted_logits, dim=-1)
            token_log_probs = torch.gather(
                log_probs, 
                dim=-1, 
                index=shifted_ids.unsqueeze(-1)
            ).squeeze(-1)
            
            # 序列平均对数概率
            sequence_log_probs = token_log_probs.sum(dim=-1)
            
        return sequence_log_probs
    
    def generate(self, input_ids: torch.Tensor, max_length: int = 100, **kwargs):
        """生成文本"""
        return self.model.generate(
            input_ids,
            max_length=max_length,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **kwargs
        )

class ReferenceModel(nn.Module):
    """参考模型（冻结）"""
    
    def __init__(self, config, use_fsdp=False):
        super().__init__()
        self.config = config
        self.use_fsdp = use_fsdp
        
        # 初始化模型
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16 if use_fsdp else torch.float16,
            device_map=None if use_fsdp else "auto",
            trust_remote_code=True
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 冻结模型
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
    
    def get_log_probs(self, input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        """计算生成序列的对数概率"""
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits
            
            shifted_logits = logits[:, :-1, :]
            shifted_ids = generated_ids[:, 1:]
            
            log_probs = F.log_softmax(shifted_logits, dim=-1)
            token_log_probs = torch.gather(
                log_probs, 
                dim=-1, 
                index=shifted_ids.unsqueeze(-1)
            ).squeeze(-1)
            
            sequence_log_probs = token_log_probs.sum(dim=-1)
            
        return sequence_log_probs
    
    def estimate_optimal_value(self, prompts: List[str], environment, num_samples: int, beta: float) -> torch.Tensor:
        """估计最优值函数 V*(x) = β log E_{y~π_ref} [exp(r(x,y)/β)]"""
        all_v_star = []
        
        with torch.no_grad():
            for prompt in prompts:
                prompt_rewards = []
                
                # 对每个prompt采样多个生成结果
                for _ in range(num_samples):
                    # 编码提示
                    inputs = self.tokenizer(prompt, return_tensors="pt")
                    if self.use_fsdp:
                        inputs = {k: v.cuda() for k, v in inputs.items()}
                    else:
                        device = next(self.model.parameters()).device
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    # 生成响应
                    generated = self.model.generate(
                        inputs['input_ids'],
                        max_length=inputs['input_ids'].shape[1] + 50,
                        num_return_sequences=1,
                        do_sample=True,
                        temperature=1.0,
                        pad_token_id=self.tokenizer.pad_token_id
                    )
                    
                    # 解码响应
                    response = self.tokenizer.decode(generated[0], skip_special_tokens=True)
                    
                    # 使用环境评估真实奖励
                    reward = self._get_environment_reward(environment, prompt, response)
                    prompt_rewards.append(reward)
                
                # 计算V*估计
                rewards_tensor = torch.tensor(prompt_rewards, dtype=torch.float32)
                if self.use_fsdp:
                    rewards_tensor = rewards_tensor.cuda()
                
                v_star = beta * torch.log(torch.mean(torch.exp(rewards_tensor / beta)))
                all_v_star.append(v_star)
        
        return torch.stack(all_v_star)
    
    def _get_environment_reward(self, environment, prompt: str, response: str) -> float:
        """从环境获取真实奖励"""
        # 重置环境
        state, info = environment.reset()
        
        # 执行动作并获取奖励
        _, reward, done, _ = environment.step(response)
        
        return reward