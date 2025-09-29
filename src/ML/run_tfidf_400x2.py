#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用400x2数据集运行TF-IDF优化器
"""

import os
import sys

def run_tfidf_400x2():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 使用400x2数据集
    data_file = "feature_analysis_results_400x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 找不到数据文件: {data_file}")
        return False
    
    print(f"✅ 使用400x2数据集: {data_file}")
    
    # 导入并运行优化器
    from fast_tfidf_optimizer import FastTFIDFOptimizer
    
    optimizer = FastTFIDFOptimizer()
    result = optimizer.run_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_tfidf_400x2()
    if success:
        print("\n🎉 400x2数据集TF-IDF优化成功达到目标!")
    else:
        print("\n⚠️ 400x2数据集TF-IDF优化未达到目标")
        print("💡 更大数据集可能需要更复杂的模型或更多调参")
    
    sys.exit(0 if success else 1)

