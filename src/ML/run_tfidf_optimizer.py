#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行TF-IDF文本优化器的包装脚本
"""

import os
import sys

def run_tfidf_optimizer():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 尝试多个数据文件（优先使用小数据集，因为TF-IDF效果可能更好）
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
    from tfidf_text_optimizer import TFIDFTextOptimizer
    
    optimizer = TFIDFTextOptimizer()
    result = optimizer.run_tfidf_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_tfidf_optimizer()
    if success:
        print("\n🎉 TF-IDF优化成功达到目标!")
    else:
        print("\n⚠️ TF-IDF优化未达到目标，继续尝试其他方案...")
    
    sys.exit(0 if success else 1)
