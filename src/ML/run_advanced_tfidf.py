#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行高级TF-IDF优化器（针对400x2数据集）
"""

import os
import sys

def run_advanced_tfidf():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 使用400x2数据集
    data_file = "feature_analysis_results_400x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 找不到数据文件: {data_file}")
        return False
    
    print(f"✅ 使用400x2数据集: {data_file}")
    
    # 导入并运行高级优化器
    from advanced_tfidf_optimizer import AdvancedTFIDFOptimizer
    
    optimizer = AdvancedTFIDFOptimizer()
    result = optimizer.run_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_advanced_tfidf()
    if success:
        print("\n🎉 400x2数据集高级TF-IDF优化成功达到目标!")
    else:
        print("\n⚠️ 400x2数据集高级TF-IDF优化未达到目标")
        print("💡 这表明数据集规模和质量对模型性能有重要影响")
        print("🔍 可能的原因：")
        print("   1. 数据噪声随样本增加而增加")
        print("   2. 需要更复杂的模型架构")
        print("   3. 特征工程需要进一步优化")
    
    sys.exit(0 if success else 1)

