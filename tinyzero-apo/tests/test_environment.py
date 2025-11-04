import unittest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from tinyzero.environment import MathEnvironment
from tinyzero.config import EnvironmentConfig

class TestMathEnvironment(unittest.TestCase):
    
    def setUp(self):
        self.config = EnvironmentConfig(task="countdown")
        self.env = MathEnvironment(self.config)
    
    def test_environment_reset(self):
        state, info = self.env.reset()
        self.assertIsInstance(state, str)
        self.assertIn("使用数字", state)
        self.assertIn("info", info)
    
    def test_countdown_evaluation(self):
        self.env.reset()
        
        # 测试正确的表达式
        reward, done = self.env._evaluate_countdown("10 * 100 - 50")
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
    
    def test_multiplication_environment(self):
        config = EnvironmentConfig(task="multiplication")
        env = MathEnvironment(config)
        state, info = env.reset()
        self.assertIn("计算", state)
    
    def test_problem_generation(self):
        train_problems = self.env.get_train_problems(10)
        self.assertEqual(len(train_problems), 10)
        
        eval_problems = self.env.get_eval_problems(5)
        self.assertEqual(len(eval_problems), 5)

if __name__ == '__main__':
    unittest.main()