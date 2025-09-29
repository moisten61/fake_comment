#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行SVM TF-IDF 400x2优化器（仿照SVM数值特征优化器的方法）
"""

import os
import sys

def run_svm_tfidf_400x2():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 使用400x2数据集
    data_file = "feature_analysis_results_400x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 找不到数据文件: {data_file}")
        return False
    
    print(f"✅ 使用400x2数据集: {data_file}")
    
    # 导入并运行SVM TF-IDF优化器
    from svm_tfidf_400x2_optimizer import SVMTFIDFOptimizer
    
    optimizer = SVMTFIDFOptimizer()
    result = optimizer.run_svm_tfidf_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_svm_tfidf_400x2()
    if success:
        print("\n🎉 SVM+TF-IDF在400x2数据集上成功达到目标!")
        print("🔍 这证明了SVM+TF-IDF组合在大数据集上的有效性")
    else:
        print("\n⚠️ SVM+TF-IDF在400x2数据集上未达到目标")
        print("💡 但仿照数值特征优化器的方法应该能获得更好的结果")
        print("📈 这有助于我们理解不同算法在大数据集上的表现")
    
    sys.exit(0 if success else 1)

