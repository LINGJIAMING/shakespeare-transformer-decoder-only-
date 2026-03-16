import torch
from torch.utils.data import Dataset, DataLoader    
from typing import Tuple, List, Dict
import logging

from ..config import DataConfig
logger = logging.getLogger(__name__)

class CharDataset(Dataset):
    """字符级语言模型数据集"""
    
    def __init__(self, text: str, block_size: int, 
                 stoi: Dict[str, int], itos: Dict[int, str]):
        self.block_size = block_size
        self.stoi = stoi
        self.itos = itos
        self.vocab_size = len(stoi)
        
        # 文本数字化
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        self.length = len(self.data)
        
        logger.info(f"Dataset created: {len(self)} samples, vocab_size: {self.vocab_size}")
    
    def __len__(self) -> int:
        return max(0, self.length - self.block_size)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # 因果语言建模：预测下一个字符
        chunk = self.data[idx:idx + self.block_size + 1]
        x = chunk[:-1]  # 输入
        y = chunk[1:]   # 目标
        return x, y
    
    def decode(self, tokens: List[int]) -> str:
        """将token IDs解码为文本"""
        return ''.join([self.itos[i] for i in tokens])
    
    def encode(self, text: str) -> List[int]:
        """将文本编码为token IDs"""
        return [self.stoi[c] for c in text]


class DataProcessor:
    """数据处理工具类"""
    
    @staticmethod
    def create_vocab(text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
        """创建字符词汇表"""
        chars = sorted(list(set(text)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        return stoi, itos
    
    @staticmethod
    def split_text(text: str, train_frac: float, val_frac: float) -> Tuple[str, str, str]:
        """分割文本为训练/验证/测试集"""
        total_len = len(text)
        train_end = int(total_len * train_frac)
        val_end = int(total_len * (train_frac + val_frac))
        
        train_text = text[:train_end]
        val_text = text[train_end:val_end]
        test_text = text[val_end:]
        
        return train_text, val_text, test_text
    
    @classmethod
    def create_datasets(cls, data_config: DataConfig) -> Tuple[CharDataset, CharDataset, CharDataset]:
        """创建完整的数据集"""
        with open(data_config.data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        stoi, itos = cls.create_vocab(text)
        train_text, val_text, test_text = cls.split_text(
            text, data_config.train_fraction, data_config.val_fraction
        )
        
        train_dataset = CharDataset(train_text, data_config.block_size, stoi, itos)
        val_dataset = CharDataset(val_text, data_config.block_size, stoi, itos)
        test_dataset = CharDataset(test_text, data_config.block_size, stoi, itos)
        
        return train_dataset, val_dataset, test_dataset