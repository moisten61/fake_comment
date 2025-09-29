#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用400x2数据集运行终极性能优化器
"""

import os
import sys

def run_ultimate_400x2():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 使用400x2数据集
    data_file = "feature_analysis_results_400x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 找不到数据文件: {data_file}")
        return False
    
    print(f"✅ 使用400x2数据集: {data_file}")
    
    # 导入并运行终极优化器
    from ultimate_performance_optimizer import UltimatePerformanceOptimizer
    
    optimizer = UltimatePerformanceOptimizer()
    result = optimizer.run_ultimate_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_ultimate_400x2()
    if success:
        print("\n🎉 400x2数据集终极优化成功达到目标!")
    else:
        print("\n⚠️ 400x2数据集终极优化未达到目标")
        print("💡 这说明数据集规模对模型性能有重要影响")
    
    sys.exit(0 if success else 1)

