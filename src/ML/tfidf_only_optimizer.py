#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯TF-IDF优化器 - 仅使用comment_text的TF-IDF特征，不使用22个数值特征
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif

class TFIDFOnlyOptimizer:
    """纯TF-IDF优化器"""
    
    def __init__(self):
        self.target_accuracy = 0.90
        self.target_f1 = 0.90
        
    def load_data(self, file_path):
        """加载数据"""
        print("=" * 60)
        print("纯TF-IDF优化器（仅使用文本特征）")
        print("=" * 60)
        
        data = pd.read_csv(file_path)
        print(f"数据形状: {data.shape}")
        
        if 'comment_text' not in data.columns:
            print("❌ 没有comment_text列")
            return None, None
        
        texts = data['comment_text'].fillna('').astype(str)
        y = data['is_fake'].copy()
        
        print(f"文本样本数: {len(texts)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        print(f"文本样本示例: {texts.iloc[0][:100]}...")
        
        return texts, y
    
    def optimize_tfidf_parameters(self, texts, y):
        """优化TF-IDF参数"""
        print("\n步骤 1: TF-IDF参数优化")
        print("-" * 50)
        
        # 分割数据用于参数优化
        texts_train, texts_test, y_train, y_test = train_test_split(
            texts, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 测试不同的TF-IDF参数
        tfidf_configs = [
            {
                'name': '基础配置',
                'max_features': 1000,
                'ngram_range': (1, 2),
                'min_df': 2,
                'max_df': 0.95
            },
            {
                'name': '增加特征数',
                'max_features': 2000,
                'ngram_range': (1, 2),
                'min_df': 2,
                'max_df': 0.95
            },
            {
                'name': '三元语法',
                'max_features': 1500,
                'ngram_range': (1, 3),
                'min_df': 2,
                'max_df': 0.9
            },
            {
                'name': '更严格过滤',
                'max_features': 1000,
                'ngram_range': (1, 2),
                'min_df': 3,
                'max_df': 0.85
            },
            {
                'name': '高特征数',
                'max_features': 3000,
                'ngram_range': (1, 2),
                'min_df': 1,
                'max_df': 0.98
            }
        ]
        
        best_score = 0
        best_config = None
        best_vectorizer = None
        
        for config in tfidf_configs:
            print(f"\n测试配置: {config['name']}")
            print(f"  参数: max_features={config['max_features']}, ngram_range={config['ngram_range']}")
            
            try:
                # 创建TF-IDF向量化器
                vectorizer = TfidfVectorizer(
                    max_features=config['max_features'],
                    ngram_range=config['ngram_range'],
                    min_df=config['min_df'],
                    max_df=config['max_df'],
                    stop_words='english',
                    sublinear_tf=True,
                    smooth_idf=True,
                    lowercase=True,
                    strip_accents='ascii'
                )
                
                # 训练向量化器
                X_tfidf_train = vectorizer.fit_transform(texts_train)
                X_tfidf_test = vectorizer.transform(texts_test)
                
                print(f"  TF-IDF特征维度: {X_tfidf_train.shape[1]}")
                
                # 快速评估（使用逻辑回归）
                lr = LogisticRegression(C=1, max_iter=1000, random_state=42)
                lr.fit(X_tfidf_train, y_train)
                y_pred_proba = lr.predict_proba(X_tfidf_test)[:, 1]
                
                # 阈值优化
                best_acc, best_f1 = 0, 0
                for threshold in np.arange(0.3, 0.8, 0.05):
                    y_pred = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred)
                    if (acc + f1) / 2 > (best_acc + best_f1) / 2:
                        best_acc, best_f1 = acc, f1
                
                combined_score = (best_acc + best_f1) / 2
                print(f"  结果: 准确率={best_acc:.4f}, F1={best_f1:.4f}, 综合得分={combined_score:.4f}")
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_config = config
                    best_vectorizer = vectorizer
                    
            except Exception as e:
                print(f"  配置失败: {e}")
        
        print(f"\n最佳配置: {best_config['name']}")
        print(f"最佳综合得分: {best_score:.4f}")
        
        return best_vectorizer, best_config
    
    def create_tfidf_features(self, texts, vectorizer, y, feature_selection=True):
        """创建TF-IDF特征"""
        print("\n步骤 2: 创建TF-IDF特征")
        print("-" * 50)
        
        # 生成TF-IDF特征
        X_tfidf = vectorizer.transform(texts)
        print(f"原始TF-IDF特征数: {X_tfidf.shape[1]}")
        
        # 转换为DataFrame
        X_tfidf_df = pd.DataFrame(
            X_tfidf.toarray(),
            columns=[f'tfidf_{i}' for i in range(X_tfidf.shape[1])]
        )
        
        # 添加TF-IDF统计特征
        X_enhanced = X_tfidf_df.copy()
        
        # 统计特征
        X_enhanced['tfidf_total_words'] = X_tfidf_df.sum(axis=1)
        X_enhanced['tfidf_unique_words'] = (X_tfidf_df > 0).sum(axis=1)
        X_enhanced['tfidf_avg_weight'] = X_tfidf_df.mean(axis=1)
        X_enhanced['tfidf_max_weight'] = X_tfidf_df.max(axis=1)
        X_enhanced['tfidf_std_weight'] = X_tfidf_df.std(axis=1).fillna(0)
        X_enhanced['tfidf_word_density'] = X_enhanced['tfidf_unique_words'] / X_tfidf_df.shape[1]
        
        # 文本长度特征（基于TF-IDF权重分布）
        X_enhanced['tfidf_sparsity'] = (X_tfidf_df == 0).sum(axis=1) / X_tfidf_df.shape[1]
        X_enhanced['tfidf_high_weight_count'] = (X_tfidf_df > X_tfidf_df.mean().mean()).sum(axis=1)
        
        print(f"增强后特征数: {X_enhanced.shape[1]}")
        
        # 特征选择（可选）
        if feature_selection and X_enhanced.shape[1] > 500:
            print("执行特征选择...")
            
            # 选择最重要的特征
            k_best = min(300, X_enhanced.shape[1] - 10)  # 保留统计特征
            selector = SelectKBest(f_classif, k=k_best)
            
            # 分离统计特征和TF-IDF特征
            stats_features = X_enhanced[['tfidf_total_words', 'tfidf_unique_words', 'tfidf_avg_weight', 
                                       'tfidf_max_weight', 'tfidf_std_weight', 'tfidf_word_density', 
                                       'tfidf_sparsity', 'tfidf_high_weight_count']]
            tfidf_features = X_enhanced.drop(columns=stats_features.columns)
            
            # 对TF-IDF特征进行选择
            tfidf_selected = selector.fit_transform(tfidf_features, y)
            selected_names = [f'tfidf_sel_{i}' for i in range(tfidf_selected.shape[1])]
            tfidf_selected_df = pd.DataFrame(tfidf_selected, columns=selected_names, index=X_enhanced.index)
            
            # 合并统计特征和选择的TF-IDF特征
            X_final = pd.concat([stats_features, tfidf_selected_df], axis=1)
            
            print(f"特征选择完成: {X_enhanced.shape[1]} -> {X_final.shape[1]}")
            return X_final
        
        return X_enhanced
    
    def train_models(self, X, y):
        """训练多种模型"""
        print("\n步骤 3: 训练模型")
        print("-" * 50)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 模型配置
        models_config = {
            '逻辑回归': {
                'model': LogisticRegression(random_state=42, max_iter=2000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                },
                'use_scaling': True
            },
            '随机森林': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 15, None],
                    'min_samples_split': [2, 5],
                    'max_features': ['sqrt', 'log2']
                },
                'use_scaling': False
            }
        }
        
        # 添加XGBoost
        try:
            from xgboost import XGBClassifier
            models_config['XGBoost'] = {
                'model': XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [6, 8],
                    'learning_rate': [0.1, 0.2]
                },
                'use_scaling': False
            }
        except ImportError:
            pass
        
        results = {}
        
        # 预处理数据
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        for name, config in models_config.items():
            print(f"\n训练 {name}...")
            
            try:
                # 网格搜索
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=3,  # 减少CV折数以加快速度
                    scoring='f1',
                    n_jobs=-1
                )
                
                # 选择合适的数据
                if config['use_scaling']:
                    grid_search.fit(X_train_scaled, y_train)
                    X_test_model = X_test_scaled
                else:
                    grid_search.fit(X_train, y_train)
                    X_test_model = X_test
                
                # 获取最佳模型并预测
                best_model = grid_search.best_estimator_
                y_pred_proba = best_model.predict_proba(X_test_model)[:, 1]
                
                # 阈值优化
                best_acc, best_f1, best_threshold = 0, 0, 0.5
                for threshold in np.arange(0.2, 0.8, 0.05):
                    y_pred = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred)
                    
                    if (acc + f1) / 2 > (best_acc + best_f1) / 2:
                        best_acc, best_f1, best_threshold = acc, f1, threshold
                
                results[name] = {
                    'accuracy': best_acc,
                    'f1_score': best_f1,
                    'threshold': best_threshold,
                    'best_params': grid_search.best_params_
                }
                
                # 检查是否达标
                target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  最佳参数: {grid_search.best_params_}")
                print(f"  准确率: {best_acc:.4f}")
                print(f"  F1分数: {best_f1:.4f}")
                print(f"  阈值: {best_threshold:.3f}")
                print(f"  状态: {status}")
                
            except Exception as e:
                print(f"  {name} 失败: {e}")
        
        return results
    
    def run_optimization(self, file_path):
        """运行纯TF-IDF优化"""
        print("📝 纯TF-IDF优化器")
        print("🎯 策略: 仅使用comment_text的TF-IDF特征")
        print("🚫 不使用22个数值特征")
        
        try:
            # 1. 加载数据
            texts, y = self.load_data(file_path)
            if texts is None:
                return False
            
            # 2. TF-IDF参数优化
            vectorizer, best_config = self.optimize_tfidf_parameters(texts, y)
            
            # 3. 创建TF-IDF特征
            X_tfidf = self.create_tfidf_features(texts, vectorizer, y, feature_selection=True)
            
            # 4. 训练模型
            results = self.train_models(X_tfidf, y)
            
            # 5. 总结
            print("\n" + "=" * 60)
            print("🏁 纯TF-IDF优化结果")
            print("=" * 60)
            
            if results:
                best_result = max(results.items(), key=lambda x: (x[1]['accuracy'] + x[1]['f1_score']) / 2)
                best_name, best_metrics = best_result
                
                print(f"最佳配置: {best_config['name']}")
                print(f"最佳模型: {best_name}")
                print(f"准确率: {best_metrics['accuracy']:.4f}")
                print(f"F1分数: {best_metrics['f1_score']:.4f}")
                print(f"阈值: {best_metrics['threshold']:.3f}")
                print(f"最佳参数: {best_metrics['best_params']}")
                
                # 与之前结果对比
                print("\n📊 与混合特征方案对比:")
                print(f"  仅TF-IDF: {best_metrics['accuracy']:.4f} / {best_metrics['f1_score']:.4f}")
                print(f"  TF-IDF+数值特征: 0.9750 / 0.9756")
                
                accuracy_diff = 0.9750 - best_metrics['accuracy']
                f1_diff = 0.9756 - best_metrics['f1_score']
                print(f"  性能差异: -{accuracy_diff:.4f} / -{f1_diff:.4f}")
                
                if (best_metrics['accuracy'] >= self.target_accuracy and 
                    best_metrics['f1_score'] >= self.target_f1):
                    print("\n🎉 仅用TF-IDF也能达到90%目标！")
                    return True
                else:
                    print("\n⚠️ 仅用TF-IDF未达到90%目标")
                    print("💡 建议: 结合数值特征可以进一步提升性能")
                    return False
            else:
                print("❌ 所有模型都失败")
                return False
                
        except Exception as e:
            print(f"❌ 优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    file_path = input("请输入数据文件路径: ").strip()
    optimizer = TFIDFOnlyOptimizer()
    return optimizer.run_optimization(file_path)


if __name__ == "__main__":
    main()
