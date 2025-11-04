import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm
import wandb
import time
import psutil
import os

from .models import PolicyModel, ReferenceModel
from .environment import MathEnvironment
from .config import TrainingConfig, APOConfig
from .fsdp_utils import print_fsdp_memory_usage

class ProblemDataset(Dataset):
    """问题数据集"""
    
    def __init__(self, problems):
        self.problems = problems
    
    def __len__(self):
        return len(self.problems)
    
    def __getitem__(self, idx):
        return self.problems[idx].prompt

class APOTrainer:
    """A*PO训练器"""
    
    def __init__(
        self,
        policy_model: PolicyModel,
        reference_model: ReferenceModel,
        environment: MathEnvironment,
        train_config: TrainingConfig,
        apo_config: APOConfig,
        use_fsdp: bool = False
    ):
        self.policy_model = policy_model
        self.ref_model = reference_model
        self.env = environment
        self.train_config = train_config
        self.apo_config = apo_config
        self.use_fsdp = use_fsdp
        
        self.device = next(policy_model.parameters()).device
        
        # 初始化优化器
        self.optimizer = torch.optim.AdamW(
            policy_model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=0.01
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=train_config.num_epochs
        )
        
        # 训练统计
        self.train_stats = {
            'total_steps': 0,
            'total_reward': 0.0,
            'total_loss': 0.0,
            'start_time': time.time()
        }
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.policy_model.train()
        total_loss = 0
        total_kl = 0
        total_reward = 0
        total_advantage = 0
        num_batches = len(dataloader)
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # 批量数据是prompts列表
            prompts = batch
            
            # 步骤1: 估计最优值函数 V*(x)
            with torch.no_grad():
                v_star = self.ref_model.estimate_optimal_value(
                    prompts, 
                    self.env,
                    self.apo_config.num_samples, 
                    self.train_config.beta
                )
            
            # 步骤2: 从策略模型采样生成并计算损失
            batch_loss = 0
            batch_kl = 0
            batch_reward = 0
            batch_advantage = 0
            valid_samples = 0
            
            for i, prompt in enumerate(prompts):
                try:
                    # 编码提示
                    inputs = self.policy_model.tokenizer(
                        prompt, 
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.policy_model.config.max_length
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    # 从策略模型采样生成
                    with torch.no_grad():
                        generated = self.policy_model.generate(
                            inputs['input_ids'],
                            max_length=inputs['input_ids'].shape[1] + 50,
                            num_return_sequences=1,
                            do_sample=True,
                            temperature=1.0,
                            pad_token_id=self.policy_model.tokenizer.pad_token_id
                        )
                    
                    # 获取策略模型的对数概率
                    policy_log_probs = self.policy_model.get_log_probs(
                        inputs['input_ids'], 
                        generated
                    )
                    
                    # 获取参考模型的对数概率
                    ref_log_probs = self.ref_model.get_log_probs(
                        inputs['input_ids'], 
                        generated
                    )
                    
                    # 解码响应并评估奖励
                    response = self.policy_model.tokenizer.decode(
                        generated[0], 
                        skip_special_tokens=True
                    )
                    reward = self._get_environment_reward(prompt, response)
                    
                    # 计算优势函数
                    advantage = reward - v_star[i].item()
                    advantage = np.clip(
                        advantage, 
                        -self.apo_config.advantage_clip, 
                        self.apo_config.advantage_clip
                    )
                    
                    # 计算KL散度
                    kl = (policy_log_probs - ref_log_probs).mean()
                    
                    # 计算A*PO损失
                    log_ratio = policy_log_probs - ref_log_probs
                    loss = F.mse_loss(
                        log_ratio, 
                        torch.tensor(advantage / self.train_config.beta).to(self.device)
                    )
                    
                    batch_loss += loss.item()
                    batch_kl += kl.item()
                    batch_reward += reward
                    batch_advantage += advantage
                    valid_samples += 1
                    
                except Exception as e:
                    print(f"Error processing sample {i}: {e}")
                    continue
            
            if valid_samples == 0:
                continue
                
            # 平均损失
            avg_batch_loss = batch_loss / valid_samples
            
            # 步骤3: 反向传播
            self.optimizer.zero_grad()
            avg_batch_loss_tensor = torch.tensor(avg_batch_loss, requires_grad=True).to(self.device)
            avg_batch_loss_tensor.backward()
            
            # 梯度裁剪
            if self.train_config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy_model.parameters(), 
                    self.train_config.max_grad_norm
                )
            
            self.optimizer.step()
            
            # 记录统计信息
            avg_batch_kl = batch_kl / valid_samples
            avg_batch_reward = batch_reward / valid_samples
            avg_batch_advantage = batch_advantage / valid_samples
            
            total_loss += avg_batch_loss
            total_kl += avg_batch_kl
            total_reward += avg_batch_reward
            total_advantage += avg_batch_advantage
            
            # 更新训练统计
            self.train_stats['total_steps'] += 1
            self.train_stats['total_loss'] += avg_batch_loss
            self.train_stats['total_reward'] += avg_batch_reward
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{avg_batch_loss:.4f}',
                'kl': f'{avg_batch_kl:.4f}',
                'reward': f'{avg_batch_reward:.4f}',
                'advantage': f'{avg_batch_advantage:.4f}'
            })
            
            # 记录到wandb
            if wandb.run is not None:
                wandb.log({
                    'train/loss': avg_batch_loss,
                    'train/kl_divergence': avg_batch_kl,
                    'train/reward': avg_batch_reward,
                    'train/advantage': avg_batch_advantage,
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'train/steps': self.train_stats['total_steps']
                })
            
            if batch_idx % self.train_config.log_interval == 0:
                print(f"Batch {batch_idx}: Loss={avg_batch_loss:.4f}, KL={avg_batch_kl:.4f}, "
                      f"Reward={avg_batch_reward:.4f}, Advantage={avg_batch_advantage:.4f}")
                
                # 打印内存使用情况
                if self.use_fsdp:
                    print_fsdp_memory_usage(self.policy_model, "Policy Model")
        
        # 计算epoch平均统计
        avg_loss = total_loss / num_batches
        avg_kl = total_kl / num_batches
        avg_reward = total_reward / num_batches
        avg_advantage = total_advantage / num_batches
        
        # 更新学习率
        self.scheduler.step()
        
        return {
            'loss': avg_loss,
            'kl_divergence': avg_kl,
            'reward': avg_reward,
            'advantage': avg_advantage
        }
    
    def _get_environment_reward(self, prompt: str, response: str) -> float:
        """从环境获取真实奖励"""
        # 这里我们直接使用环境来评估
        # 注意：这假设prompt可以直接作为环境状态
        _, reward, done, _ = self.env.step(response)
        return reward
    
    def evaluate(self, eval_problems, num_samples: int = 50) -> Dict[str, float]:
        """全面评估模型性能"""
        self.policy_model.eval()
        
        total_reward = 0
        success_count = 0
        total_steps = 0
        response_lengths = []
        
        eval_problems = eval_problems[:num_samples]
        
        with torch.no_grad():
            for problem in tqdm(eval_problems, desc="Evaluating"):
                prompt = problem.prompt
                
                inputs = self.policy_model.tokenizer(prompt, return_tensors="pt").to(self.device)
                
                generated = self.policy_model.generate(
                    inputs.input_ids,
                    max_length=inputs.input_ids.shape[1] + 100,
                    num_return_sequences=1,
                    do_sample=False,  # 评估时使用贪婪解码
                    temperature=1.0
                )
                
                response = self.policy_model.tokenizer.decode(generated[0], skip_special_tokens=True)
                reward = self._get_environment_reward(prompt, response)
                
                total_reward += reward
                response_lengths.append(len(response.split()))
                total_steps += 1
                
                if reward >= 0.8:  # 成功阈值
                    success_count += 1
        
        accuracy = success_count / len(eval_problems)
        avg_reward = total_reward / len(eval_problems)
        avg_response_length = np.mean(response_lengths)
        
        # 计算训练效率指标
        training_time = time.time() - self.train_stats['start_time']
        memory_info = psutil.Process().memory_info()
        memory_gb = memory_info.rss / 1024**3
        
        metrics = {
            'accuracy': accuracy,
            'avg_reward': avg_reward,
            'success_count': success_count,
            'total_evaluations': len(eval_problems),
            'avg_response_length': avg_response_length,
            'training_time_hours': training_time / 3600,
            'memory_usage_gb': memory_gb,
            'total_training_steps': self.train_stats['total_steps'],
            'avg_reward_per_step': self.train_stats['total_reward'] / max(1, self.train_stats['total_steps']),
            'avg_loss_per_step': self.train_stats['total_loss'] / max(1, self.train_stats['total_steps'])
        }
        
        return metrics
    
    def save_checkpoint(self, path: str, epoch: int, metrics: Dict):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'policy_model_state_dict': self.policy_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_stats': self.train_stats,
            'metrics': metrics,
            'config': {
                'train': self.train_config,
                'apo': self.apo_config
            }
        }
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")