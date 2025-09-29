#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI虚假评论检测 - 机器学习分类器
支持多种算法对比分析
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class FakeReviewClassifier:
    """虚假评论分类器"""
    
    def __init__(self):
        """初始化分类器"""
        self.models = {}
        self.results = {}
        self.feature_columns = [
            'if_story', 'if_process', 'if_recommend_natural', 'if_oral', 
            'if_natural', 'if_short_long', 'if_personal', 'if_friend', 
            'if_both_sides', 'if_hesitant', 'if_details', 'if_grammar_error', 
            'if_subjective', 'if_logical_jump', 'if_structured', 'if_logical', 
            'if_emotional', 'if_brief', 'if_promote', 'if_too_positive', 
            'if_parallel_short', 'if_persuasive'
        ]
        
    def load_data(self, file_path):
        """加载数据"""
        try:
            print(f"正在加载数据文件: {file_path}")
            self.data = pd.read_csv(file_path)
            print(f"数据加载成功！")
            print(f"数据形状: {self.data.shape}")
            print(f"列名: {list(self.data.columns)}")
            
            # 检查目标变量分布
            print(f"\n目标变量分布:")
            print(f"真实评论 (is_fake=0): {sum(self.data['is_fake'] == 0)} 个")
            print(f"虚假评论 (is_fake=1): {sum(self.data['is_fake'] == 1)} 个")
            
            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False
    
    def preprocess_data(self):
        """数据预处理"""
        print("\n开始数据预处理...")
        
        # 检查特征列是否存在
        missing_features = [col for col in self.feature_columns if col not in self.data.columns]
        if missing_features:
            print(f"警告：缺少以下特征列: {missing_features}")
            self.feature_columns = [col for col in self.feature_columns if col in self.data.columns]
        
        # 提取特征和目标变量
        X = self.data[self.feature_columns].copy()
        y = self.data['is_fake'].copy()
        
        # 处理缺失值
        print(f"缺失值统计:")
        missing_count = X.isnull().sum().sum()
        if missing_count > 0:
            print(f"发现 {missing_count} 个缺失值，使用众数填充")
            for col in X.columns:
                if X[col].isnull().sum() > 0:
                    mode_val = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
                    X[col].fillna(mode_val, inplace=True)
        else:
            print("没有发现缺失值")
        
        # 确保所有特征都是数值型
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        
        print(f"预处理完成！特征维度: {X.shape}")
        print(f"使用的特征: {list(X.columns)}")
        
        return X, y
    
    def initialize_models(self):
        """初始化机器学习模型"""
        print("\n初始化机器学习模型...")
        
        self.models = {
            '逻辑回归': LogisticRegression(random_state=42, max_iter=1000),
            '朴素贝叶斯': GaussianNB(),
            'K近邻': KNeighborsClassifier(n_neighbors=5),
            '决策树': DecisionTreeClassifier(random_state=42, max_depth=10),
            '支持向量机': SVC(random_state=42, probability=True),
            '线性判别分析': LinearDiscriminantAnalysis()
        }
        
        print(f"已初始化 {len(self.models)} 个模型:")
        for name in self.models.keys():
            print(f"  - {name}")
    
    def train_and_evaluate(self, X, y, test_size=0.2):
        """训练和评估模型"""
        print(f"\n开始训练和评估模型...")
        print(f"训练集比例: {1-test_size:.1%}, 测试集比例: {test_size:.1%}")
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # 标准化特征
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 存储结果
        self.results = {}
        
        print("\n开始训练各个模型...")
        
        for name, model in self.models.items():
            print(f"\n训练 {name}...")
            
            try:
                # 训练模型
                if name in ['逻辑回归', '支持向量机', '线性判别分析']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # 计算评估指标
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                # 交叉验证
                if name in ['逻辑回归', '支持向量机', '线性判别分析']:
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
                else:
                    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
                
                # 存储结果
                self.results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'y_test': y_test,
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                print(f"  准确率: {accuracy:.4f}")
                print(f"  精确率: {precision:.4f}")
                print(f"  召回率: {recall:.4f}")
                print(f"  F1分数: {f1:.4f}")
                print(f"  AUC: {auc:.4f}")
                print(f"  交叉验证: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
                
            except Exception as e:
                print(f"  训练失败: {e}")
                continue
        
        return X_train, X_test, y_train, y_test, scaler
    
    def generate_report(self, output_dir="src/ML"):
        """生成分析报告"""
        print(f"\n生成分析报告...")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 生成性能对比表
        results_df = pd.DataFrame({
            '模型': list(self.results.keys()),
            '准确率': [self.results[name]['accuracy'] for name in self.results.keys()],
            '精确率': [self.results[name]['precision'] for name in self.results.keys()],
            '召回率': [self.results[name]['recall'] for name in self.results.keys()],
            'F1分数': [self.results[name]['f1_score'] for name in self.results.keys()],
            'AUC': [self.results[name]['auc'] for name in self.results.keys()],
            '交叉验证均值': [self.results[name]['cv_mean'] for name in self.results.keys()],
            '交叉验证标准差': [self.results[name]['cv_std'] for name in self.results.keys()]
        })
        
        # 按准确率排序
        results_df = results_df.sort_values('准确率', ascending=False)
        
        # 保存CSV
        csv_file = os.path.join(output_dir, f"ml_classification_results_{timestamp}.csv")
        results_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        # 2. 生成详细报告
        report_file = os.path.join(output_dir, f"ml_classification_report_{timestamp}.md")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# AI虚假评论检测 - 机器学习分类报告\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 数据集信息
            f.write("## 数据集信息\n\n")
            f.write(f"- 总样本数: {len(self.data)}\n")
            f.write(f"- 特征维度: {len(self.feature_columns)}\n")
            f.write(f"- 真实评论: {sum(self.data['is_fake'] == 0)} 个\n")
            f.write(f"- 虚假评论: {sum(self.data['is_fake'] == 1)} 个\n\n")
            
            # 使用的特征
            f.write("## 使用的特征\n\n")
            for i, feature in enumerate(self.feature_columns, 1):
                f.write(f"{i}. {feature}\n")
            f.write("\n")
            
            # 模型性能对比
            f.write("## 模型性能对比\n\n")
            f.write("| 模型 | 准确率 | 精确率 | 召回率 | F1分数 | AUC | 交叉验证 |\n")
            f.write("|------|--------|--------|--------|--------|-----|----------|\n")
            
            for _, row in results_df.iterrows():
                f.write(f"| {row['模型']} | {row['准确率']:.4f} | {row['精确率']:.4f} | "
                       f"{row['召回率']:.4f} | {row['F1分数']:.4f} | {row['AUC']:.4f} | "
                       f"{row['交叉验证均值']:.4f}±{row['交叉验证标准差']:.4f} |\n")
            
            f.write("\n")
            
            # 最佳模型
            best_model = results_df.iloc[0]['模型']
            f.write(f"## 最佳模型: {best_model}\n\n")
            f.write(f"- 准确率: {results_df.iloc[0]['准确率']:.4f}\n")
            f.write(f"- 精确率: {results_df.iloc[0]['精确率']:.4f}\n")
            f.write(f"- 召回率: {results_df.iloc[0]['召回率']:.4f}\n")
            f.write(f"- F1分数: {results_df.iloc[0]['F1分数']:.4f}\n")
            f.write(f"- AUC: {results_df.iloc[0]['AUC']:.4f}\n\n")
            
            # 详细分类报告
            f.write("## 详细分类报告\n\n")
            for name in self.results.keys():
                f.write(f"### {name}\n\n")
                report = classification_report(
                    self.results[name]['y_test'], 
                    self.results[name]['y_pred'],
                    target_names=['真实评论', '虚假评论']
                )
                f.write("```\n")
                f.write(report)
                f.write("\n```\n\n")
        
        print(f"报告已保存:")
        print(f"  - CSV结果: {csv_file}")
        print(f"  - 详细报告: {report_file}")
        
        return results_df
    
    def run_interactive(self):
        """运行交互式分类流程"""
        print("="*60)
        print("AI虚假评论检测 - 机器学习分类器")
        print("="*60)
        
        # 1. 输入数据文件路径
        while True:
            file_path = input("\n请输入数据文件路径 (CSV格式): ").strip()
            if not file_path:
                print("路径不能为空，请重新输入")
                continue
            
            if not os.path.exists(file_path):
                print(f"文件不存在: {file_path}")
                continue
            
            if self.load_data(file_path):
                break
        
        # 2. 数据预处理
        X, y = self.preprocess_data()
        
        # 3. 选择测试集比例
        while True:
            try:
                test_size = input("\n请输入测试集比例 (0.1-0.5, 默认0.2): ").strip()
                if not test_size:
                    test_size = 0.2
                else:
                    test_size = float(test_size)
                
                if 0.1 <= test_size <= 0.5:
                    break
                else:
                    print("测试集比例应在0.1-0.5之间")
            except ValueError:
                print("请输入有效的数字")
        
        # 4. 初始化模型
        self.initialize_models()
        
        # 5. 训练和评估
        X_train, X_test, y_train, y_test, scaler = self.train_and_evaluate(X, y, test_size)
        
        # 6. 生成报告
        results_df = self.generate_report()
        
        # 7. 显示总结
        print("\n" + "="*60)
        print("分类结果总结")
        print("="*60)
        print(f"最佳模型: {results_df.iloc[0]['模型']}")
        print(f"最高准确率: {results_df.iloc[0]['准确率']:.4f}")
        print(f"对应F1分数: {results_df.iloc[0]['F1分数']:.4f}")
        
        print("\n所有模型准确率排名:")
        for i, (_, row) in enumerate(results_df.iterrows(), 1):
            print(f"{i}. {row['模型']}: {row['准确率']:.4f}")
        
        print("\n分析完成！")


def main():
    """主函数"""
    classifier = FakeReviewClassifier()
    classifier.run_interactive()


if __name__ == "__main__":
    main()
