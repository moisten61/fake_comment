#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行纯TF-IDF优化器（不使用数值特征）
"""

import os
import sys

def run_tfidf_only():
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
    from tfidf_only_optimizer import TFIDFOnlyOptimizer
    
    optimizer = TFIDFOnlyOptimizer()
    result = optimizer.run_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_tfidf_only()
    if success:
        print("\n🎉 纯TF-IDF优化成功达到目标!")
    else:
        print("\n⚠️ 纯TF-IDF优化未达到目标")
        print("💡 建议结合数值特征以获得最佳性能")
    
    sys.exit(0 if success else 1)
