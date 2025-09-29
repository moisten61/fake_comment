#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速运行高性能优化器
目标：准确率和F1分数都达到90%
"""

import os
import sys

def main():
    print("🎯 高性能逻辑回归优化器")
    print("目标：准确率 ≥ 90%, F1分数 ≥ 90%")
    print("=" * 50)
    
    # 推荐的数据文件
    recommended_files = [
        "feature_analysis_results_100x2_gpt-5-chat.csv",
        "feature_analysis_results_400x2_gpt-5-chat.csv"
    ]
    
    print("推荐的数据文件:")
    for i, file in enumerate(recommended_files, 1):
        exists = "✓" if os.path.exists(file) else "✗"
        print(f"  {i}. {file} {exists}")
    
    # 用户选择
    print("\n选择数据文件:")
    print("1. 使用100x2数据集 (高质量小样本)")
    print("2. 使用400x2数据集 (大样本)")
    print("3. 自定义路径")
    
    while True:
        choice = input("请选择 (1/2/3): ").strip()
        if choice in ['1', '2', '3']:
            break
        print("请输入1、2或3")
    
    if choice == '1':
        file_path = recommended_files[0]
    elif choice == '2':
        file_path = recommended_files[1]
    else:
        file_path = input("请输入数据文件路径: ").strip()
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return
    
    print(f"✅ 使用数据文件: {file_path}")
    
    try:
        # 导入并运行优化器
        from high_performance_optimizer import HighPerformanceOptimizer
        
        optimizer = HighPerformanceOptimizer()
        results = optimizer.run_high_performance_optimization(file_path)
        
        if results is not None:
            # 显示最终结果
            print("\n" + "="*60)
            print("🏁 最终结果:")
            print("="*60)
            
            best_model = results.iloc[0]
            print(f"最佳模型: {best_model['model']}")
            print(f"准确率: {best_model['accuracy']:.4f} ({'✅' if best_model['accuracy'] >= 0.90 else '❌'} 90%目标)")
            print(f"F1分数: {best_model['f1_score']:.4f} ({'✅' if best_model['f1_score'] >= 0.90 else '❌'} 90%目标)")
            print(f"精确率: {best_model['precision']:.4f}")
            print(f"召回率: {best_model['recall']:.4f}")
            print(f"AUC: {best_model['auc']:.4f}")
            
            if best_model['target_met']:
                print("\n🎉 恭喜！双90%目标达成！")
            else:
                print("\n💪 继续努力！可以尝试其他优化策略。")
        
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("请确保high_performance_optimizer.py在同一目录下")
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
