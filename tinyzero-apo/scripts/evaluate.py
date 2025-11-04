#!/usr/bin/env python3
import os
import sys
import torch
import argparse
import json
from datetime import datetime

# 添加src到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from tinyzero import PolicyModel, MathEnvironment
from tinyzero.config import ModelConfig, EnvironmentConfig

def load_model(model_path, config):
    """加载训练好的模型"""
    model = PolicyModel(config)
    
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location='cpu')
        if 'policy_model_state_dict' in state_dict:
            model.load_state_dict(state_dict['policy_model_state_dict'])
        else:
            model.load_state_dict(state_dict)
        print(f"✅ 模型从 {model_path} 加载成功")
    else:
        print(f"❌ 模型文件 {model_path} 不存在")
        return None
    
    model.eval()
    return model

def evaluate_model(model, environment, num_problems=50):
    """评估模型性能"""
    results = {
        'total_problems': num_problems,
        'correct_answers': 0,
        'total_reward': 0.0,
        'problem_details': []
    }
    
    device = next(model.parameters()).device
    
    for i in range(num_problems):
        # 重置环境
        state, info = environment.reset(eval_mode=True)
        problem = info['problem']
        
        # 编码提示
        inputs = model.tokenizer(state, return_tensors="pt").to(device)
        
        # 生成响应
        with torch.no_grad():
            generated = model.generate(
                inputs.input_ids,
                max_length=inputs.input_ids.shape[1] + 100,
                num_return_sequences=1,
                do_sample=False,  # 评估时使用贪婪解码
                temperature=1.0,
                pad_token_id=model.tokenizer.pad_token_id
            )
        
        # 解码响应
        response = model.tokenizer.decode(generated[0], skip_special_tokens=True)
        
        # 评估奖励
        _, reward, done, step_info = environment.step(response)
        
        # 记录结果
        problem_result = {
            'problem_id': i,
            'problem': state,
            'response': response,
            'reward': reward,
            'correct': reward >= 0.8,  # 成功阈值
            'target': problem.target if hasattr(problem, 'target') else None
        }
        
        results['problem_details'].append(problem_result)
        results['total_reward'] += reward
        if reward >= 0.8:
            results['correct_answers'] += 1
        
        if (i + 1) % 10 == 0:
            print(f"已完成 {i+1}/{num_problems} 个问题评估")
    
    # 计算最终指标
    results['accuracy'] = results['correct_answers'] / num_problems
    results['average_reward'] = results['total_reward'] / num_problems
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Evaluate TinyZero Model')
    parser.add_argument('--model-path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--task', type=str, default='countdown', choices=['countdown', 'multiplication'])
    parser.add_argument('--num-problems', type=int, default=50, help='Number of problems to evaluate')
    parser.add_argument('--output-dir', type=str, default='./eval_results', help='Output directory for results')
    
    args = parser.parse_args()
    
    # 创建配置
    model_config = ModelConfig()
    env_config = EnvironmentConfig(task=args.task)
    
    # 初始化环境
    environment = MathEnvironment(env_config)
    
    # 加载模型
    model = load_model(args.model_path, model_config)
    if model is None:
        return
    
    # 运行评估
    print(f"开始评估模型在 {args.task} 任务上的表现...")
    results = evaluate_model(model, environment, args.num_problems)
    
    # 保存结果
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(args.output_dir, f"eval_results_{args.task}_{timestamp}.json")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 打印摘要
    print("\n" + "="*50)
    print("评估结果摘要:")
    print(f"任务类型: {args.task}")
    print(f"评估问题数量: {results['total_problems']}")
    print(f"正确答案数量: {results['correct_answers']}")
    print(f"准确率: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"平均奖励: {results['average_reward']:.4f}")
    print(f"详细结果保存至: {output_file}")
    print("="*50)
    
    # 打印一些示例
    print("\n示例问题与回答:")
    for i, detail in enumerate(results['problem_details'][:3]):
        print(f"\n示例 {i+1}:")
        print(f"问题: {detail['problem']}")
        print(f"回答: {detail['response'][:100]}...")
        print(f"奖励: {detail['reward']}, 正确: {detail['correct']}")

if __name__ == "__main__":
    main()