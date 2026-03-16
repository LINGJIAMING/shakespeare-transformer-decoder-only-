import logging
import sys
from pathlib import Path
from typing import Optional

def setup_logging(log_dir: str, level: str = "INFO") -> logging.Logger:
    """设置日志配置"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建logger
    logger = logging.getLogger("shakespeare_transformer")
    logger.setLevel(getattr(logging, level))
    
    # 清除已有的handler
    logger.handlers.clear()
    
    # 文件handler
    file_handler = logging.FileHandler(log_dir / "training.log")
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    )
    
    # 控制台handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    )
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger