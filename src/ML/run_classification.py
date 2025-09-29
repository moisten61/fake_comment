#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速运行脚本 - AI虚假评论检测机器学习分类
"""

import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

try:
    from src.ML.ml_classification import FakeReviewClassifier
    
    def main():
        print("开始运行AI虚假评论检测分类器...")
        classifier = FakeReviewClassifier()
        classifier.run_interactive()
    
    if __name__ == "__main__":
        main()
        
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保已安装所需的Python包:")
    print("pip install pandas numpy scikit-learn matplotlib seaborn")
    sys.exit(1)
