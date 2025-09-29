#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行SVM数值特征优化器（仅使用22个数值特征）
"""

import os
import sys

def run_svm_numerical():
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
    from svm_numerical_optimizer import SVMNumericalOptimizer
    
    optimizer = SVMNumericalOptimizer()
    result = optimizer.run_svm_numerical_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_svm_numerical()
    if success:
        print("\n🎉 SVM数值特征优化成功达到目标!")
    else:
        print("\n⚠️ SVM数值特征优化未达到目标")
        print("💡 这表明文本特征(TF-IDF)对提升性能确实很重要")
    
    sys.exit(0 if success else 1)

