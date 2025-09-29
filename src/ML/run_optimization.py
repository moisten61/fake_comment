#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接运行逻辑回归优化 - 使用指定的数据文件
"""

import os
import sys

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("🚀 开始逻辑回归优化 - 目标90%以上综合性能")
    print("="*60)
    
    # 指定数据文件路径
    data_file = "feature_analysis_results_100x2_gpt-5-chat.csv"
    
    # 检查文件是否存在
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        print("请确保数据文件在当前目录下")
        return
    
    print(f"✅ 找到数据文件: {data_file}")
    
    try:
        # 导入优化器
        from logistic_regression_optimizer import LogisticRegressionOptimizer
        
        # 创建优化器实例
        optimizer = LogisticRegressionOptimizer()
        
        # 运行完整优化流程
        print("\n开始优化流程...")
        results = optimizer.run_optimization(
            file_path=data_file,
            test_size=0.2,      # 20%测试集
            cv_folds=5,         # 5折交叉验证
            n_iter=50           # 50次随机搜索迭代
        )
        
        # 检查结果
        if results:
            performance = results['comprehensive_performance']
            print(f"\n{'='*60}")
            print("🎯 最终结果")
            print(f"{'='*60}")
            print(f"综合性能: {performance:.4f}")
            print(f"准确率: {results['accuracy']:.4f}")
            print(f"F1分数: {results['f1_score']:.4f}")
            print(f"AUC: {results['auc']:.4f}")
            
            if performance >= 0.90:
                print(f"\n🎉 恭喜！综合性能 {performance:.4f} 已达到90%目标！")
            else:
                print(f"\n⚠️ 综合性能 {performance:.4f} 未达到90%目标")
                print(f"差距: {0.90 - performance:.4f}")
                print("建议查看生成的报告获取优化建议")
        else:
            print("\n❌ 优化失败，请检查错误信息")
            
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("请确保所有依赖包已安装:")
        print("pip install pandas numpy scikit-learn matplotlib seaborn")
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
