import unittest
import sys
import os
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from tinyzero.models import PolicyModel, ReferenceModel
from tinyzero.config import ModelConfig

class TestModels(unittest.TestCase):
    
    def setUp(self):
        self.config = ModelConfig(model_name="Qwen/Qwen2.5-0.5B")
    
    def test_policy_model_initialization(self):
        model = PolicyModel(self.config)
        self.assertIsNotNone(model.model)
        self.assertIsNotNone(model.tokenizer)
    
    def test_reference_model_initialization(self):
        model = ReferenceModel(self.config)
        # 检查模型是否被冻结
        for param in model.model.parameters():
            self.assertFalse(param.requires_grad)
    
    def test_log_probs_calculation(self):
        model = PolicyModel(self.config)
        tokenizer = model.tokenizer
        
        # 创建测试输入
        text = "Hello world"
        inputs = tokenizer(text, return_tensors="pt")
        
        # 测试对数概率计算
        with torch.no_grad():
            log_probs = model.get_log_probs(inputs.input_ids, inputs.input_ids)
            self.assertIsInstance(log_probs, torch.Tensor)
            self.assertEqual(log_probs.shape[0], 1)  # batch size

if __name__ == '__main__':
    unittest.main()