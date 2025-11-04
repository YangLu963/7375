#!/usr/bin/env python3
"""
TinyZero A*PO 演示脚本
"""

import sys
import os

# 添加src到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from tinyzero import PolicyModel, MathEnvironment
from tinyzero.config import ModelConfig, EnvironmentConfig

def demo_countdown():
    """演示倒计时任务"""
    print("=== TinyZero Countdown Demo ===")
    
    # 初始化环境
    env_config = EnvironmentConfig(task="countdown")
    env = MathEnvironment(env_config)
    
    # 初始化模型（使用预训练或训练好的模型）
    model_config = ModelConfig()
    model = PolicyModel(model_config)
    
    # 运行几个演示问题
    for i in range(3):
        print(f"\n--- Problem {i+1} ---")
        state, info = env.reset(eval_mode=True)
        print(f"Problem: {state}")
        
        # 这里可以加载训练好的模型进行推理
        # 当前使用随机动作演示
        action = "让我思考一下..."
        next_state, reward, done, info = env.step(action)
        
        print(f"Action: {action}")
        print(f"Reward: {reward}, Done: {done}")

def demo_multiplication():
    """演示乘法任务"""
    print("\n=== TinyZero Multiplication Demo ===")
    
    env_config = EnvironmentConfig(task="multiplication")
    env = MathEnvironment(env_config)
    
    for i in range(3):
        print(f"\n--- Problem {i+1} ---")
        state, info = env.reset(eval_mode=True)
        print(f"Problem: {state}")
        
        action = "计算结果..."
        next_state, reward, done, info = env.step(action)
        
        print(f"Action: {action}")
        print(f"Reward: {reward}, Done: {done}")

if __name__ == "__main__":
    demo_countdown()
    demo_multiplication()