import unittest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from tinyzero.apo_trainer import APOTrainer
from tinyzero.models import PolicyModel, ReferenceModel
from tinyzero.environment import MathEnvironment
from tinyzero.config import ModelConfig, TrainingConfig, EnvironmentConfig, APOConfig

class TestTrainer(unittest.TestCase):
    
    def setUp(self):
        self.model_config = ModelConfig()
        self.train_config = TrainingConfig(batch_size=2, num_epochs=1)
        self.env_config = EnvironmentConfig()
        self.apo_config = APOConfig()
    
    def test_trainer_initialization(self):
        policy_model = PolicyModel(self.model_config)
        ref_model = ReferenceModel(self.model_config)
        env = MathEnvironment(self.env_config)
        
        trainer = APOTrainer(policy_model, ref_model, env, self.train_config, self.apo_config)
        self.assertIsNotNone(trainer)
    
    def test_loss_computation(self):
        # 测试损失计算逻辑
        policy_model = PolicyModel(self.model_config)
        ref_model = ReferenceModel(self.model_config)
        env = MathEnvironment(self.env_config)
        
        trainer = APOTrainer(policy_model, ref_model, env, self.train_config, self.apo_config)
        
        # 创建模拟数据测试损失计算
        # 这里可以添加具体的测试逻辑

if __name__ == '__main__':
    unittest.main()