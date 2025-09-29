#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速运行逻辑回归优化器
"""

import os
import sys

def main():
    """主函数"""
    print("🚀 逻辑回归优化器 - 目标：90%以上综合性能")
    print("="*60)
    
    # 默认数据文件路径
    default_path = "src/feature_extract/feature_analysis_results_100x2_gpt-5-chat.csv"
    
    print(f"默认数据文件: {default_path}")
    use_default = input("使用默认路径吗？(y/n，默认y): ").strip().lower()
    
    if use_default in ['', 'y', 'yes']:
        file_path = default_path
    else:
        file_path = input("请输入数据文件路径: ").strip()
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return
    
    # 导入并运行优化器
    try:
        from logistic_regression_optimizer import LogisticRegressionOptimizer
        
        optimizer = LogisticRegressionOptimizer()
        results = optimizer.run_optimization(file_path)
        
        if results and results['comprehensive_performance'] >= 0.90:
            print("\n🎉 成功！综合性能已达到90%以上！")
        elif results:
            print(f"\n⚠️ 综合性能 {results['comprehensive_performance']:.4f}，未达到90%目标")
        else:
            print("\n❌ 优化失败")
            
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("请确保已安装所需依赖包")
    except Exception as e:
        print(f"❌ 运行错误: {e}")

if __name__ == "__main__":
    main()
