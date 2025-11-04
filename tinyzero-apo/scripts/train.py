#!/usr/bin/env python3
import os
import sys
import torch
import argparse
from datetime import datetime
import torch.distributed as dist

# 添加src到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from tinyzero import PolicyModel, ReferenceModel, MathEnvironment, ProblemDataset
from tinyzero import APOTrainer
from tinyzero.config import ModelConfig, TrainingConfig, EnvironmentConfig, APOConfig, FSDPConfig
from tinyzero.fsdp_utils import setup_fsdp_model, fsdp_save_model

def setup_distributed():
    """设置分布式训练"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        
        return rank, world_size, local_rank
    else:
        return 0, 1, 0

def main():
    parser = argparse.ArgumentParser(description='Train TinyZero with A*PO')
    parser.add_argument('--task', type=str, default='countdown', choices=['countdown', 'multiplication'])
    parser.add_argument('--model', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--output-dir', type=str, default='./outputs')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--use-fsdp', action='store_true', help='Use PyTorch FSDP')
    parser.add_argument('--eval-only', action='store_true', help='Only run evaluation')
    
    args = parser.parse_args()
    
    # 设置分布式训练
    rank, world_size, local_rank = setup_distributed()
    is_main_process = rank == 0
    
    # 创建配置
    model_config = ModelConfig(model_name=args.model)
    train_config = TrainingConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta
    )
    env_config = EnvironmentConfig(task=args.task)
    apo_config = APOConfig()
    fsdp_config = FSDPConfig(use_fsdp=args.use_fsdp)
    
        # 初始化模型和环境
    if is_main_process:
        print("Initializing models and environment...")
    
    # 初始化环境
    env = MathEnvironment(env_config)
    
    # 初始化模型
    policy_model = PolicyModel(model_config, use_fsdp=args.use_fsdp)
    ref_model = ReferenceModel(model_config, use_fsdp=args.use_fsdp)
    
    # 应用FSDP
    if args.use_fsdp:
        policy_model = setup_fsdp_model(policy_model, fsdp_config, rank=local_rank)
        # 参考模型通常不需要FSDP，因为它是冻结的
    
    # 初始化训练器
    trainer = APOTrainer(policy_model, ref_model, env, train_config, apo_config, args.use_fsdp)
    
    # 准备数据
    train_problems = env.get_train_problems(100)  # 使用100个问题训练
    eval_problems = env.get_eval_problems(50)     # 使用50个问题评估
    
    train_dataset = ProblemDataset(train_problems)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=0  # 在分布式训练中通常设为0
    )
    
    # 初始化wandb（仅在主进程）
    if is_main_process and args.use_wandb:
        import wandb
        wandb.init(
            project="tinyzero-apo",
            name=f"{args.task}-fsdp" if args.use_fsdp else args.task,
            config={
                "task": args.task,
                "model": args.model,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "beta": args.beta,
                "use_fsdp": args.use_fsdp,
                "world_size": world_size
            }
        )
    
    # 创建输出目录
    if is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # 如果是评估模式
    if args.eval_only:
        if is_main_process:
            print("Running evaluation only...")
            metrics = trainer.evaluate(eval_problems)
            print("\n=== Evaluation Results ===")
            for key, value in metrics.items():
                print(f"{key}: {value}")
        return
    
    # 训练循环
    if is_main_process:
        print("Starting training...")
    
    for epoch in range(train_config.num_epochs):
        if is_main_process:
            print(f"\n=== Epoch {epoch+1}/{train_config.num_epochs} ===")
        
        # 训练
        train_metrics = trainer.train_epoch(train_dataloader, epoch)
        
        # 评估（仅在主进程）
        if is_main_process and (epoch % train_config.eval_interval == 0 or epoch == train_config.num_epochs - 1):
            eval_metrics = trainer.evaluate(eval_problems)
            print(f"Eval - Accuracy: {eval_metrics['accuracy']:.4f}, "
                  f"Avg Reward: {eval_metrics['avg_reward']:.4f}, "
                  f"Training Time: {eval_metrics['training_time_hours']:.2f}h")
            
            if args.use_wandb:
                wandb.log({
                    'eval/accuracy': eval_metrics['accuracy'],
                    'eval/avg_reward': eval_metrics['avg_reward'],
                    'eval/success_count': eval_metrics['success_count'],
                    'eval/training_time': eval_metrics['training_time_hours'],
                    'eval/memory_usage': eval_metrics['memory_usage_gb']
                })
        
        # 保存检查点（仅在主进程）
        if is_main_process and (epoch % train_config.save_interval == 0 or epoch == train_config.num_epochs - 1):
            checkpoint_path = os.path.join(
                args.output_dir, 
                f"checkpoint_epoch_{epoch}.pt"
            )
            
            # 使用FSDP安全的保存方式
            if args.use_fsdp:
                fsdp_save_model(policy_model, checkpoint_path)
            else:
                trainer.save_checkpoint(checkpoint_path, epoch, eval_metrics if 'eval_metrics' in locals() else {})
            
            print(f"Checkpoint saved to {checkpoint_path}")
    
    # 保存最终模型（仅在主进程）
    if is_main_process:
        final_model_path = os.path.join(args.output_dir, "final_model.pt")
        if args.use_fsdp:
            fsdp_save_model(policy_model, final_model_path)
        else:
            torch.save(policy_model.state_dict(), final_model_path)
        print(f"Final model saved to {final_model_path}")
        
        # 打印最终统计
        final_metrics = trainer.evaluate(eval_problems)
        print("\n=== Final Results ===")
        for key, value in final_metrics.items():
            print(f"{key}: {value}")
        
        # 计算预估成本（基于A10G GPU）
        total_hours = final_metrics['training_time_hours']
        cost_per_hour = 1.10  # A10G在Modal上的大致价格
        total_cost = total_hours * cost_per_hour
        print(f"Estimated Compute Cost: ${total_cost:.2f}")
    
    if is_main_process and args.use_wandb:
        wandb.finish()
    
    # 清理分布式进程
    if args.use_fsdp:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()