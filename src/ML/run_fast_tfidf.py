#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接运行快速TF-IDF优化器
"""

import os
import sys

def run_fast_tfidf():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 数据文件
    data_file = "feature_analysis_results_100x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 找不到数据文件: {data_file}")
        return False
    
    print(f"✅ 使用数据集: {data_file}")
    
    # 导入并运行优化器
    from fast_tfidf_optimizer import FastTFIDFOptimizer
    
    optimizer = FastTFIDFOptimizer()
    result = optimizer.run_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_fast_tfidf()
    if success:
        print("\n🎉 TF-IDF优化成功达到目标!")
    else:
        print("\n⚠️ TF-IDF优化未达到目标，继续尝试其他方案...")
    
    sys.exit(0 if success else 1)
