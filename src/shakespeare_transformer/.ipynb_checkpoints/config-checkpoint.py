from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    """模型配置参数"""
    d_model: int = 512
    num_heads: int = 8
    dff: int = 2048
    num_layers: int = 6
    vocab_size: int = 65
    max_seq_len: int = 1024
    dropout_rate: float = 0.1
    activation: str = "gelu"

@dataclass
class TrainingConfig:
    """训练配置参数"""
    batch_size: int = 64
    learning_rate: float = 3e-4
    num_epochs: int = 10
    warmup_steps: int = 1000
    gradient_clip_val: float = 1.0
    eval_interval: int = 500
    save_interval: int = 1000

@dataclass
class DataConfig:
    """数据配置参数"""
    data_path: str = "data/shakespeare.txt"
    block_size: int = 256
    train_fraction: float = 0.9
    val_fraction: float = 0.05
    test_fraction: float = 0.05

@dataclass
class ProjectConfig:
    """项目全局配置"""
    project_name: str = "shakespeare-transformer"
    seed: int = 42
    device: str = "auto"  # 改为auto
    log_dir: str = "outputs/logs"
    model_dir: str = "outputs/models"