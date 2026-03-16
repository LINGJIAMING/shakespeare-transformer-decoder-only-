import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from .layers import DecoderBlock
from .positional_encoding import PositionalEncoding

class ShakespeareTransformer(nn.Module):
    """Decoder-only Transformer语言模型"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 词嵌入
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout_rate
        )
        
        # Decoder层堆叠
        self.decoder_layers = nn.ModuleList([
            DecoderBlock(config.d_model, config.num_heads, config.dff, config.dropout_rate)
            for _ in range(config.num_layers)
        ])
        
        # 输出层
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.output_projection = nn.Linear(config.d_model, config.vocab_size)
        
        # 权重初始化
        self.apply(self._init_weights)
        
        # 计算参数量
        total_params = sum(p.numel() for p in self.parameters())
        print(f"模型参数量: {total_params:,}")
    
    def _init_weights(self, module):
        """权重初始化"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def create_causal_mask(self, seq_len: int) -> torch.Tensor:
        """创建因果掩码（防止看到未来信息）"""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
    
    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> tuple:
        """
        前向传播
        
        Args:
            x: 输入token IDs, shape (batch_size, seq_len)
            targets: 目标token IDs, shape (batch_size, seq_len)
        
        Returns:
            logits: 预测logits, shape (batch_size, seq_len, vocab_size)
            loss: 损失值（如果提供了targets）
        """
        batch_size, seq_len = x.shape
        
        # 词嵌入 + 位置编码
        x = self.token_embedding(x) * math.sqrt(self.config.d_model)
        x = self.pos_encoding(x)
        
        # 创建因果掩码
        causal_mask = self.create_causal_mask(seq_len).to(x.device)
        
        # 通过decoder层
        for layer in self.decoder_layers:
            x = layer(x, causal_mask)
        
        # 输出投影
        x = self.layer_norm(x)
        logits = self.output_projection(x)
        
        # 计算损失（如果提供了targets）
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), 
                targets.view(-1), 
                ignore_index=-100
            )
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_length: int, temperature: float = 1.0) -> torch.Tensor:
        """文本生成"""
        self.eval()
    # 确保prompt在正确的设备上
        model_device = next(self.parameters()).device
        if prompt.device != model_device:
            print(f"移动prompt从 {prompt.device} 到 {model_device}")
            prompt = prompt.to(model_device)
        
        print(f"生成开始 - prompt设备: {prompt.device}, 模型设备: {model_device}")
        print(f"prompt形状: {prompt.shape}")
          
        for _ in range(max_length):
            # 前向传播（只使用最后block_size个token）
            logits, _ = self.forward(prompt[:, -self.config.max_seq_len:])
            
            # 取最后一个token的logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # 采样
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # 添加到序列
            prompt = torch.cat([prompt, next_token], dim=1)
        
        return prompt
