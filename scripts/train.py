#!/usr/bin/env python3
"""
训练脚本 - Shakespeare Transformer 语言模型
"""

import torch
import sys
from pathlib import Path

# 添加src到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shakespeare_transformer.config import ModelConfig, TrainingConfig, DataConfig, ProjectConfig
from shakespeare_transformer.data.dataset import DataProcessor
from shakespeare_transformer.models.transformer import ShakespeareTransformer
from shakespeare_transformer.training.trainer import Trainer
from shakespeare_transformer.utils.logger import setup_logging

def check_and_download_data(data_config):
    """检查数据文件是否存在，如果不存在则下载"""
    data_path = Path(data_config.data_path)
    
    if not data_path.exists():
        print(f"数据文件不存在: {data_path}")
        print("正在尝试下载数据...")
        
        # 导入并运行下载脚本
        download_script = Path(__file__).parent / "download_data.py"
        if download_script.exists():
            import subprocess
            subprocess.run([sys.executable, str(download_script)], check=True)
        else:
            print("下载脚本不存在，请手动创建数据文件")
            return False
    
    return data_path.exists()

def main():
    # 配置
    project_config = ProjectConfig()
    model_config = ModelConfig()
    training_config = TrainingConfig()
    data_config = DataConfig()
    
    # 在运行时确定设备
    import torch
    if project_config.device == "auto":
        project_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 检查数据文件
    if not check_and_download_data(data_config):
        print("数据文件准备失败，退出训练")
        return
    
    # 设置日志
    logger = setup_logging(project_config.log_dir)
    logger.info("开始 Shakespeare Transformer 训练")
    
    # 设置随机种子
    torch.manual_seed(project_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(project_config.seed)
    
    try:
        # 准备数据
        logger.info("准备数据集...")
        train_dataset, val_dataset, test_dataset = DataProcessor.create_datasets(data_config)
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=training_config.batch_size, 
            shuffle=True,
            num_workers=0  # 在Windows上设为0避免问题
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, 
            batch_size=training_config.batch_size, 
            shuffle=False,
            num_workers=0
        )
        
        # 更新词汇表大小
        model_config.vocab_size = train_dataset.vocab_size
        model_config.max_seq_len = data_config.block_size
        
        # 创建模型
        logger.info("创建模型...")
        model = ShakespeareTransformer(model_config)
        
        # 创建训练器并开始训练 - 传递两个配置对象
        trainer = Trainer(model, train_loader, val_loader, project_config, training_config)
        trainer.train()
        
        logger.info("训练完成！")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()