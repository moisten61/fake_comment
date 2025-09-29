#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试脚本，验证数据文件访问
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_data_access():
    """测试数据文件访问"""
    print("测试数据文件访问...")
    
    base_dir = Path(__file__).parent.parent
    truthful_dir = base_dir / "data/op_spam_v1.4/positive_polarity/truthful_from_TripAdvisor"
    deceptive_dir = base_dir / "data/op_spam_v1.4/positive_polarity/deceptive_from_MTurk"
    
    print(f"基础目录: {base_dir}")
    print(f"真实评论目录: {truthful_dir}")
    print(f"虚假评论目录: {deceptive_dir}")
    
    # 检查目录是否存在
    if not truthful_dir.exists():
        print(f"❌ 真实评论目录不存在: {truthful_dir}")
        return False
    else:
        print("✅ 真实评论目录存在")
    
    if not deceptive_dir.exists():
        print(f"❌ 虚假评论目录不存在: {deceptive_dir}")
        return False
    else:
        print("✅ 虚假评论目录存在")
    
    # 统计文件数量
    truthful_count = 0
    deceptive_count = 0
    
    for fold_dir in truthful_dir.iterdir():
        if fold_dir.is_dir() and fold_dir.name.startswith('fold'):
            fold_files = list(fold_dir.glob('*.txt'))
            truthful_count += len(fold_files)
            print(f"  {fold_dir.name}: {len(fold_files)} 个真实评论文件")
    
    for fold_dir in deceptive_dir.iterdir():
        if fold_dir.is_dir() and fold_dir.name.startswith('fold'):
            fold_files = list(fold_dir.glob('*.txt'))
            deceptive_count += len(fold_files)
            print(f"  {fold_dir.name}: {len(fold_files)} 个虚假评论文件")
    
    print(f"\n总计:")
    print(f"  真实评论文件: {truthful_count} 个")
    print(f"  虚假评论文件: {deceptive_count} 个")
    
    # 读取示例文件
    if truthful_count > 0:
        first_truthful = None
        for fold_dir in truthful_dir.iterdir():
            if fold_dir.is_dir() and fold_dir.name.startswith('fold'):
                txt_files = list(fold_dir.glob('*.txt'))
                if txt_files:
                    first_truthful = txt_files[0]
                    break
        
        if first_truthful:
            try:
                with open(first_truthful, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                print(f"\n示例真实评论 ({first_truthful.name}):")
                print(f"  长度: {len(content)} 字符")
                print(f"  内容预览: {content[:100]}...")
            except Exception as e:
                print(f"❌ 读取示例文件失败: {e}")
    
    return True

if __name__ == "__main__":
    if test_data_access():
        print("\n✅ 数据访问测试通过!")
    else:
        print("\n❌ 数据访问测试失败!")
