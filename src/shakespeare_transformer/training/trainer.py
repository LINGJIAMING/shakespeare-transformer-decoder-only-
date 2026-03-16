import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import logging
from typing import Dict, Tuple, Optional
import time
import os
from pathlib import Path

# 修改导入
from ..config import ProjectConfig  # 改为导入ProjectConfig

logger = logging.getLogger(__name__)

class Trainer:
    """模型训练器"""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, project_config: ProjectConfig, training_config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.project_config = project_config  # 保存project_config
        self.training_config = training_config  # 保存training_config
        
        self.optimizer = AdamW(
            model.parameters(), 
            lr=training_config.learning_rate,  # 使用training_config中的参数
            weight_decay=0.01,
            betas=(0.9, 0.95)
        )
        
        # 使用project_config中的device
        self.device = torch.device(project_config.device)
        self.model.to(self.device)
        
        # 学习率调度器（带warmup）
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=training_config.learning_rate,
            epochs=training_config.num_epochs,
            steps_per_epoch=len(train_loader)
        )
        
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # 创建输出目录
        Path(project_config.model_dir).mkdir(parents=True, exist_ok=True)
        Path(project_config.log_dir).mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, (x, y) in enumerate(self.train_loader):
            start_time = time.time()
            
            # 数据转移到设备
            x, y = x.to(self.device), y.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            logits, loss = self.model(x, y)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪 - 使用training_config中的参数
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.training_config.gradient_clip_val)
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            self.global_step += 1
            
            # 打印训练信息
            if batch_idx % 100 == 0:
                batch_time = time.time() - start_time
                current_lr = self.scheduler.get_last_lr()[0]
                logger.info(
                    f"Epoch {epoch} | Batch {batch_idx}/{num_batches} | "
                    f"Loss: {loss.item():.4f} | LR: {current_lr:.2e} | "
                    f"Time: {batch_time:.3f}s"
                )
            
            # 验证和保存检查点 - 使用training_config中的间隔参数
            if self.global_step % self.training_config.eval_interval == 0:
                val_loss = self.validate()
                logger.info(f"Validation Loss: {val_loss:.4f}")
                
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, f"best_model.pth")
                
                self.model.train()
        
        return total_loss / num_batches
    
    def validate(self) -> float:
        """验证集评估"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for x, y in self.val_loader:
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, y)
                total_loss += loss.item()
        
        return total_loss / num_batches
    
    def save_checkpoint(self, epoch: int, filename: str):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'project_config': self.project_config.__dict__,
            'training_config': self.training_config.__dict__
        }
        
        torch.save(checkpoint, os.path.join(self.project_config.model_dir, filename))
        logger.info(f"Checkpoint saved: {filename}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    def train(self):
        """完整训练流程"""
        logger.info("开始训练...")
        
        for epoch in range(1, self.training_config.num_epochs + 1):
            epoch_start = time.time()
            
            # 训练一个epoch
            train_loss = self.train_epoch(epoch)
            
            # 验证
            val_loss = self.validate()
            
            epoch_time = time.time() - epoch_start
            logger.info(
                f"Epoch {epoch} completed | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Time: {epoch_time:.2f}s"
            )
            
            # 保存检查点 - 使用training_config中的保存间隔
            if epoch % self.training_config.save_interval == 0:
                self.save_checkpoint(epoch, f"checkpoint_epoch_{epoch}.pth")
        
        logger.info("训练完成！")