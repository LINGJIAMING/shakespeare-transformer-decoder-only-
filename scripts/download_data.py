#!/usr/bin/env python3
"""
下载莎士比亚数据集
"""

import os
import requests
from pathlib import Path

def download_shakespeare_data():
    """下载莎士比亚文本数据"""
    # 创建数据目录
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # 莎士比亚文本URL（来自Karpathy的char-rnn项目）
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    
    # 下载文件
    print("正在下载莎士比亚数据集...")
    response = requests.get(url)
    
    if response.status_code == 200:
        # 保存文件
        file_path = data_dir / "shakespeare.txt"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        print(f"数据集已下载到: {file_path}")
        print(f"文件大小: {len(response.text):,} 字符")
        
        # 显示样本
        print("\n数据样本:")
        print(response.text[:500])
    else:
        print(f"下载失败，状态码: {response.status_code}")

def create_sample_data():
    """创建示例数据（如果下载失败）"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    sample_text = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!"""

    file_path = data_dir / "shakespeare.txt"
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(sample_text)
    
    print(f"示例数据已创建: {file_path}")

if __name__ == "__main__":
    try:
        download_shakespeare_data()
    except Exception as e:
        print(f"下载失败: {e}")
        print("创建示例数据...")
        create_sample_data()