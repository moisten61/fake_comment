#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行SVM 400x2数值特征优化器（仅使用22个特征，不使用TF-IDF）
"""

import sys
import os

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)

from svm_400x2_optimizer import SVM400x2Optimizer

def main():
    print("🚀 启动SVM 400x2数值特征优化器")
    print("🔧 策略: 仅使用22个数值特征，不使用TF-IDF")
    print("=" * 50)
    
    # 数据文件路径
    data_file = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/feature_analysis_results_400x2_gpt-5-chat.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        return False
    
    print(f"📊 数据文件: {data_file}")
    
    # 创建优化器并运行
    optimizer = SVM400x2Optimizer()
    success = optimizer.run_svm_optimization(data_file)
    
    if success:
        print("\n🎉 SVM 400x2数值特征优化成功完成！")
        return True
    else:
        print("\n❌ SVM 400x2数值特征优化未达到目标")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)