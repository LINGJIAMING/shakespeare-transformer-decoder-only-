#!/usr/bin/env python3
"""
文本生成脚本 - 使用训练好的 Shakespeare Transformer 模型
"""

import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shakespeare_transformer.config import ModelConfig, ProjectConfig , DataConfig
from shakespeare_transformer.data.dataset import DataProcessor, CharDataset
from shakespeare_transformer.models.transformer import ShakespeareTransformer

def load_model(checkpoint_path: str, config: ModelConfig) -> ShakespeareTransformer:
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = ShakespeareTransformer(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

def generate_text(model: ShakespeareTransformer, dataset: CharDataset, 
                 prompt: str, max_length: int = 100, temperature: float = 0.8,device: str = 'cpu') -> str:
    """生成文本"""
    model.eval()
    
    # 编码提示文本
    tokens = dataset.encode(prompt)
    input_tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
    
    with torch.no_grad():
        generated_tokens = model.generate(input_tensor, max_length, temperature)
    
    # 解码生成的文本
    generated_text = dataset.decode(generated_tokens[0].tolist())
    return generated_text

def main():
    # 配置
    project_config = ProjectConfig()
    model_config = ModelConfig()
    data_config = DataConfig()
    # 1. 修复 device
    import torch
    if project_config.device == "auto":
        project_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {project_config.device}")
    # 关键修改：设置与训练时相同的序列长度
    model_config.max_seq_len = 256  # 覆盖默认的1024，与DataConfig.block_size保持一致
    
    # 加载数据（用于词汇表）
    with open(data_config.data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    stoi, itos = DataProcessor.create_vocab(text)
    dataset = CharDataset(text[:100], data_config.block_size, stoi, itos)  # 仅用于词汇表
    
    # 加载模型
    checkpoint_path = "outputs/models/best_model.pth"
    model = load_model(checkpoint_path, model_config)
    model.to(project_config.device)
    
    # 交互式生成
    print("Shakespeare Transformer 文本生成器")
    print("输入 'quit' 退出")
    
    while True:
        prompt = input("\n输入提示文本: ").strip()
        if prompt.lower() == 'quit':
            break
        
        if not prompt:
            prompt = "To be or not to be"
        generated = generate_text(model, dataset, prompt, 
                         max_length=200, 
                         temperature=0.7,
                         device=project_config.device)  # 加上 device 参数
        
        print(f"\n生成结果: {generated}")

if __name__ == "__main__":
    main()
