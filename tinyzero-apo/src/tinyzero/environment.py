import random
import re
import math
from typing import Tuple, List, Dict, Any
import numpy as np
from dataclasses import dataclass

@dataclass
class Problem:
    prompt: str
    numbers: List[int]
    target: int
    solution: str = ""

class MathEnvironment:
    """数学环境：倒计时和乘法任务"""
    
    def __init__(self, config):
        self.config = config
        self.task = config.task
        self.max_steps = config.max_steps
        self._generate_problems()
        self.reset()
    
    def _generate_problems(self):
        """生成训练和评估问题"""
        self.train_problems = []
        self.eval_problems = []
        
        if self.task == "countdown":
            self._generate_countdown_problems()
        else:  # multiplication
            self._generate_multiplication_problems()
    
    def _generate_countdown_problems(self):
        """生成倒计时问题"""
        for i in range(self.config.num_train_problems):
            numbers = random.sample(range(1, 101), 6)
            target = random.randint(100, 1000)
            prompt = f"使用数字 {numbers} 通过加减乘除得到 {target}"
            self.train_problems.append(Problem(prompt, numbers, target))
            
        for i in range(self.config.num_eval_problems):
            numbers = random.sample(range(1, 101), 6)
            target = random.randint(100, 1000)
            prompt = f"使用数字 {numbers} 通过加减乘除得到 {target}"
            self.eval_problems.append(Problem(prompt, numbers, target))
    
    def _generate_multiplication_problems(self):
        """生成乘法问题"""
        for i in range(self.config.num_train_problems):
            num1 = random.randint(10, 9999)
            num2 = random.randint(10, 9999)
            answer = num1 * num2
            prompt = f"计算 {num1} × {num2}"
            self.train_problems.append(Problem(prompt, [num1, num2], answer))
            
        for i in range(self.config.num_eval_problems):
            num1 = random.randint(10, 9999)
            num2 = random.randint(10, 9999)
            answer = num1 * num2
            prompt = f"计算 {num1} × {num2}"
            self.eval_problems.append(Problem(prompt, [num1, num2], answer))
    
    def reset(self, eval_mode=False) -> Tuple[str, Dict[str, Any]]:
        """重置环境"""
        self.step_count = 0
        self.history = []
        self.used_numbers = set()
        
        if eval_mode:
            problem = random.choice(self.eval_problems)
        else:
            problem = random.choice(self.train_problems)
            
        self.current_problem = problem
        self.current_state = problem.prompt
        
        info = {
            "step": self.step_count,
            "history": self.history.copy(),
            "problem": problem
        }
        
        return problem.prompt, info
    
    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """执行一步动作"""
        self.step_count += 1
        self.history.append(action)
        
        # 评估动作
        if self.task == "countdown":
            reward, done = self._evaluate_countdown(action)
        else:  # multiplication
            reward, done = self._evaluate_multiplication(action)
        
        # 步数惩罚
        if not done:
            reward += self.config.reward_step
        
        # 检查最大步数
        if self.step_count >= self.config.max_steps:
            done = True
            if reward == 0:  # 如果没有完成，给予惩罚
                reward = self.config.reward_incorrect
        
        next_state = self.current_state
        info = {
            "step": self.step_count,
            "history": self.history.copy(),
            "done": done,
            "problem": self.current_problem
        }
        
        return next_state, reward, done, info
    
    def _evaluate_countdown(self, action: str) -> Tuple[float, bool]:
        """评估倒计时动作"""
        try:
            # 提取使用的数字和表达式
            numbers_used = self._extract_numbers(action)
            expression = self._extract_expression(action)
            
            if not numbers_used or not expression:
                return self.config.reward_incorrect, False
            
            # 检查是否使用了允许的数字
            if not all(n in self.current_problem.numbers for n in numbers_used):
                return self.config.reward_incorrect, False
            
            # 检查数字是否重复使用
            for num in numbers_used:
                if num in self.used_numbers:
                    return self.config.reward_incorrect, False
                self.used_numbers.add(num)
            
            # 计算表达式结果
            result = eval(expression)
            
            if result == self.current_problem.target:
                return self.config.reward_correct, True
            elif abs(result - self.current_problem.target) <= 5:  # 接近奖励
                return 0.5, False
            else:
                return 0.0, False
                
        except:
            return self.config.reward_incorrect, False
    
    def _evaluate_multiplication(self, action: str) -> Tuple[float, bool]:
        """评估乘法动作"""
        try:
            # 提取数字答案
            numbers = re.findall(r'\d+', action)
            if numbers:
                answer = int(numbers[-1])  # 取最后一个数字作为答案
                if answer == self.current_problem.target:
                    return self.config.reward_correct, True
                elif abs(answer - self.current_problem.target) / self.current_problem.target < 0.1:  # 接近奖励
                    return 0.3, False
                else:
                    return self.config.reward_incorrect, False
            return 0.0, False
        except:
            return self.config.reward_incorrect, False
    
    def _extract_numbers(self, text: str) -> List[int]:
        """从文本中提取数字"""
        return [int(match) for match in re.findall(r'\b\d+\b', text)]
    
    def _extract_expression(self, text: str) -> str:
        """从文本中提取数学表达式"""
        # 查找数学表达式
        patterns = [
            r'(\d+[\s]*[+\-*/][\s]*\d+(?:[\s]*[+\-*/][\s]*\d+)*)',
            r'表达式[:：]\s*([^。]+)',
            r'计算[:：]\s*([^。]+)',
            r'结果是\s*([^。]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                expr = match.group(1)
                # 安全检查：只允许数字和基本运算符
                if re.match(r'^[\d\s+\-*/().]+$', expr):
                    return expr
        return ""
    
    def get_train_problems(self, count: int = None) -> List[Problem]:
        """获取训练问题"""
        if count is None:
            return self.train_problems
        return random.sample(self.train_problems, min(count, len(self.train_problems)))
    
    def get_eval_problems(self, count: int = None) -> List[Problem]:
        """获取评估问题"""
        if count is None:
            return self.eval_problems
        return random.sample(self.eval_problems, min(count, len(self.eval_problems)))