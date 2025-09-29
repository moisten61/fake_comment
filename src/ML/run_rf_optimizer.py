#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行随机森林优化器的包装脚本
"""

import os
import sys

def run_rf_optimizer():
    # 确保在正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 数据文件路径
    data_file = "feature_analysis_results_400x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        # 尝试100x2数据
        data_file = "feature_analysis_results_100x2_gpt-5-chat.csv"
        if not os.path.exists(data_file):
            print(f"❌ 数据文件不存在: {data_file}")
            return False
        print(f"✅ 使用100x2数据集: {data_file}")
    else:
        print(f"✅ 使用400x2数据集: {data_file}")
    
    # 导入并运行优化器
    from random_forest_optimizer import RandomForestOptimizer
    
    optimizer = RandomForestOptimizer()
    result = optimizer.run_rf_optimization(data_file)
    
    return result

if __name__ == "__main__":
    success = run_rf_optimizer()
    if success:
        print("\n🎉 随机森林优化成功达到目标!")
    else:
        print("\n⚠️ 随机森林优化未达到目标，继续尝试其他方案...")
    
    sys.exit(0 if success else 1)
