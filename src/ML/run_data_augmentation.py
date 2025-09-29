#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行数据增强优化器的包装脚本
"""

import os
import sys

def run_data_augmentation():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 尝试多个数据文件
    data_files = [
        "feature_analysis_results_100x2_gpt-5-chat.csv",  # 先用小数据集
        "feature_analysis_results_400x2_gpt-5-chat.csv"
    ]
    
    data_file = None
    for file in data_files:
        if os.path.exists(file):
            data_file = file
            break
    
    if not data_file:
        print("❌ 找不到数据文件")
        return False
    
    print(f"✅ 使用数据集: {data_file}")
    
    # 导入并运行优化器
    from data_augmentation_optimizer import DataAugmentationOptimizer
    
    optimizer = DataAugmentationOptimizer()
    result = optimizer.run_data_augmentation_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_data_augmentation()
    if success:
        print("\n🎉 数据增强优化成功达到目标!")
    else:
        print("\n⚠️ 数据增强优化未达到目标，继续尝试其他方案...")
    
    sys.exit(0 if success else 1)
