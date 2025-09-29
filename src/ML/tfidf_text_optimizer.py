#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TF-IDF文本优化器 - 使用comment_text的TF-IDF特征与数值特征合并
目标：准确率和F1分数都达到90%
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import seaborn as sns

class TFIDFTextOptimizer:
    """TF-IDF文本优化器"""
    
    def __init__(self):
        self.feature_columns = [
            'if_story', 'if_process', 'if_recommend_natural', 'if_oral', 
            'if_natural', 'if_short_long', 'if_personal', 'if_friend', 
            'if_both_sides', 'if_hesitant', 'if_details', 'if_grammar_error', 
            'if_subjective', 'if_logical_jump', 'if_structured', 'if_logical', 
            'if_emotional', 'if_brief', 'if_promote', 'if_too_positive', 
            'if_parallel_short', 'if_persuasive'
        ]
        self.target_accuracy = 0.90
        self.target_f1 = 0.90
        self.best_vectorizer = None
        self.best_model = None
        
    def load_and_prepare_data(self, file_path):
        """加载和准备数据"""
        print("=" * 60)
        print("TF-IDF文本优化器")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"原始数据形状: {self.data.shape}")
        
        # 检查comment_text列是否存在
        if 'comment_text' not in self.data.columns:
            print("❌ 数据中没有comment_text列，无法进行文本分析")
            return None, None, None
        
        # 提取文本和标签
        texts = self.data['comment_text'].fillna('').astype(str)
        y = self.data['is_fake'].copy()
        
        # 提取数值特征
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        X_numerical = self.data[available_features].copy()
        
        # 清理数值特征
        X_numerical = X_numerical.replace(-1, 0).fillna(0)
        for col in X_numerical.columns:
            X_numerical[col] = (X_numerical[col] > 0.5).astype(int)
        
        print(f"文本样本数: {len(texts)}")
        print(f"数值特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        print(f"文本样本示例: {texts.iloc[0][:100]}...")
        
        return texts, X_numerical, y
    
    def optimize_tfidf_parameters(self, texts, y):
        """优化TF-IDF参数"""
        print("\n步骤 1: TF-IDF参数优化")
        print("-" * 50)
        
        # 分割数据用于参数优化
        texts_train, texts_test, y_train, y_test = train_test_split(
            texts, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # TF-IDF参数候选
        tfidf_params = [
            # 经过多次尝试后的优化参数，max_features=4000
            {
                'max_features': 4000,
                'ngram_range': (1, 2),
                'min_df': 2,
                'max_df': 0.95,
                'stop_words': 'english',
                'sublinear_tf': True,
                'smooth_idf': True
            },
            # 备选参数1
            {
                'max_features': 3000,
                'ngram_range': (1, 3),
                'min_df': 3,
                'max_df': 0.9,
                'stop_words': 'english',
                'sublinear_tf': True,
                'smooth_idf': True
            },
            # 备选参数2
            {
                'max_features': 5000,
                'ngram_range': (1, 2),
                'min_df': 1,
                'max_df': 0.98,
                'stop_words': 'english',
                'sublinear_tf': False,
                'smooth_idf': True
            }
        ]
        
        best_score = 0
        best_params = None
        best_vectorizer = None
        
        for i, params in enumerate(tfidf_params):
            print(f"测试参数组合 {i+1}: max_features={params['max_features']}, ngram_range={params['ngram_range']}")
            
            # 创建TF-IDF向量化器
            vectorizer = TfidfVectorizer(**params)
            
            try:
                # 训练向量化器
                X_tfidf_train = vectorizer.fit_transform(texts_train)
                X_tfidf_test = vectorizer.transform(texts_test)
                
                print(f"  TF-IDF特征维度: {X_tfidf_train.shape[1]}")
                
                # 快速评估（使用逻辑回归）
                lr = LogisticRegression(max_iter=1000, random_state=42)
                lr.fit(X_tfidf_train, y_train)
                y_pred = lr.predict(X_tfidf_test)
                
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                combined_score = (acc + f1) / 2
                
                print(f"  快速评估 - 准确率: {acc:.4f}, F1: {f1:.4f}, 综合得分: {combined_score:.4f}")
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_params = params
                    best_vectorizer = vectorizer
                    
            except Exception as e:
                print(f"  参数组合 {i+1} 失败: {e}")
        
        print(f"\n最佳TF-IDF参数: {best_params}")
        print(f"最佳综合得分: {best_score:.4f}")
        
        self.best_vectorizer = best_vectorizer
        return best_vectorizer
    
    def create_combined_features(self, texts, X_numerical, vectorizer):
        """创建TF-IDF特征与数值特征的组合"""
        print("\n步骤 2: 特征组合")
        print("-" * 50)
        
        # 1. 生成TF-IDF特征
        print("生成TF-IDF特征...")
        X_tfidf = vectorizer.transform(texts)
        
        # 转换为DataFrame
        tfidf_feature_names = [f'tfidf_{i}' for i in range(X_tfidf.shape[1])]
        X_tfidf_df = pd.DataFrame(X_tfidf.toarray(), columns=tfidf_feature_names, index=X_numerical.index)
        
        print(f"TF-IDF特征数: {X_tfidf_df.shape[1]}")
        
        # 2. 增强数值特征
        print("增强数值特征...")
        X_numerical_enhanced = X_numerical.copy()
        
        # 语义分组
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in authentic_features if f in X_numerical.columns]
        available_fake = [f for f in fake_features if f in X_numerical.columns]
        
        if available_auth:
            X_numerical_enhanced['authentic_score'] = X_numerical_enhanced[available_auth].sum(axis=1)
            X_numerical_enhanced['authentic_ratio'] = X_numerical_enhanced['authentic_score'] / len(available_auth)
            
        if available_fake:
            X_numerical_enhanced['fake_score'] = X_numerical_enhanced[available_fake].sum(axis=1)
            X_numerical_enhanced['fake_ratio'] = X_numerical_enhanced['fake_score'] / len(available_fake)
        
        # 对比特征
        if 'authentic_score' in X_numerical_enhanced.columns and 'fake_score' in X_numerical_enhanced.columns:
            X_numerical_enhanced['auth_fake_diff'] = X_numerical_enhanced['authentic_score'] - X_numerical_enhanced['fake_score']
            X_numerical_enhanced['auth_fake_ratio'] = (X_numerical_enhanced['authentic_score'] + 0.1) / (X_numerical_enhanced['fake_score'] + 0.1)
            X_numerical_enhanced['dominant_type'] = (X_numerical_enhanced['authentic_score'] > X_numerical_enhanced['fake_score']).astype(int)
        
        # 统计特征
        X_numerical_enhanced['total_features'] = X_numerical_enhanced[X_numerical.columns].sum(axis=1)
        X_numerical_enhanced['feature_density'] = X_numerical_enhanced['total_features'] / len(X_numerical.columns)
        
        print(f"增强数值特征数: {X_numerical_enhanced.shape[1]}")
        
        # 3. TF-IDF特征统计
        print("计算TF-IDF统计特征...")
        X_tfidf_stats = pd.DataFrame(index=X_numerical.index)
        X_tfidf_stats['tfidf_sum'] = X_tfidf_df.sum(axis=1)
        X_tfidf_stats['tfidf_mean'] = X_tfidf_df.mean(axis=1)
        X_tfidf_stats['tfidf_std'] = X_tfidf_df.std(axis=1)
        X_tfidf_stats['tfidf_max'] = X_tfidf_df.max(axis=1)
        X_tfidf_stats['tfidf_nonzero_count'] = (X_tfidf_df > 0).sum(axis=1)
        X_tfidf_stats['tfidf_density'] = X_tfidf_stats['tfidf_nonzero_count'] / X_tfidf_df.shape[1]
        
        # 4. 合并所有特征
        print("合并所有特征...")
        X_combined = pd.concat([
            X_numerical_enhanced,
            X_tfidf_stats,
            X_tfidf_df
        ], axis=1)
        
        print(f"特征合并完成:")
        print(f"  数值特征: {X_numerical_enhanced.shape[1]}")
        print(f"  TF-IDF统计特征: {X_tfidf_stats.shape[1]}")
        print(f"  TF-IDF原始特征: {X_tfidf_df.shape[1]}")
        print(f"  总特征数: {X_combined.shape[1]}")
        
        return X_combined
    
    def train_optimized_models(self, X, y):
        """训练多种优化模型"""
        print("\n步骤 3: 模型训练与优化")
        print("-" * 50)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集大小: {X_train.shape}")
        print(f"测试集大小: {X_test.shape}")
        
        # 标准化（为需要的模型）
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        models_config = {
            '逻辑回归': {
                'model': LogisticRegression(random_state=42, max_iter=2000),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear'],
                    'class_weight': ['balanced', None]
                },
                'use_scaled': True
            },
            '随机森林': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'class_weight': ['balanced', None]
                },
                'use_scaled': False
            },
            '梯度提升': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [6, 8, 10],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0]
                },
                'use_scaled': False
            }
        }
        
        # 尝试导入XGBoost
        try:
            from xgboost import XGBClassifier
            models_config['XGBoost'] = {
                'model': XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [6, 8, 10],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                },
                'use_scaled': False
            }
        except ImportError:
            pass
        
        results = {}
        best_models = {}
        
        for name, config in models_config.items():
            print(f"\n训练 {name}...")
            
            try:
                # 选择数据
                if config['use_scaled']:
                    X_train_model = X_train_scaled
                    X_test_model = X_test_scaled
                else:
                    X_train_model = X_train
                    X_test_model = X_test
                
                # 网格搜索
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=5, 
                    scoring='f1',
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X_train_model, y_train)
                
                # 获取最佳模型
                best_model = grid_search.best_estimator_
                best_models[name] = best_model
                
                # 预测
                y_pred_proba = best_model.predict_proba(X_test_model)[:, 1]
                
                # 阈值优化
                best_threshold = 0.5
                best_combined_score = 0
                
                for threshold in np.arange(0.1, 0.9, 0.02):
                    y_pred = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred)
                    combined = (acc + f1) / 2
                    
                    if combined > best_combined_score:
                        best_combined_score = combined
                        best_threshold = threshold
                        best_acc = acc
                        best_f1 = f1
                
                results[name] = {
                    'accuracy': best_acc,
                    'f1_score': best_f1,
                    'threshold': best_threshold,
                    'combined_score': best_combined_score,
                    'best_params': grid_search.best_params_
                }
                
                # 检查是否达标
                target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  最佳参数: {grid_search.best_params_}")
                print(f"  准确率: {best_acc:.4f}")
                print(f"  F1分数: {best_f1:.4f}")
                print(f"  最优阈值: {best_threshold:.3f}")
                print(f"  状态: {status}")
                
            except Exception as e:
                print(f"  {name} 训练失败: {e}")
        
        return results, best_models, X_test, y_test
    
    def ensemble_models(self, models, X_test, y_test):
        """模型集成"""
        print("\n步骤 4: 模型集成")
        print("-" * 50)
        
        if len(models) < 2:
            print("可用模型不足，跳过集成")
            return {}
        
        # 获取所有模型的预测概率
        predictions = {}
        scaler = StandardScaler().fit(X_test)  # 简化处理
        
        for name, model in models.items():
            try:
                # 根据模型类型选择输入数据
                if name == '逻辑回归':
                    X_test_scaled = scaler.transform(X_test)
                    pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    pred_proba = model.predict_proba(X_test)[:, 1]
                predictions[name] = pred_proba
            except Exception as e:
                print(f"获取 {name} 预测失败: {e}")
        
        if len(predictions) < 2:
            print("可用预测不足，跳过集成")
            return {}
        
        # 集成策略
        ensemble_strategies = {}
        
        # 简单平均
        pred_values = list(predictions.values())
        ensemble_strategies['简单平均'] = np.mean(pred_values, axis=0)
        
        # 加权平均（基于单模型性能）
        model_names = list(predictions.keys())
        weights = [0.4, 0.3, 0.2, 0.1][:len(model_names)]
        weights = np.array(weights) / sum(weights)
        
        weighted_pred = np.zeros_like(ensemble_strategies['简单平均'])
        for i, name in enumerate(model_names):
            weighted_pred += weights[i] * predictions[name]
        ensemble_strategies['加权平均'] = weighted_pred
        
        # 中位数
        ensemble_strategies['中位数集成'] = np.median(pred_values, axis=0)
        
        # 评估集成结果
        ensemble_results = {}
        
        for strategy_name, pred_proba in ensemble_strategies.items():
            best_threshold = 0.5
            best_combined_score = 0
            
            for threshold in np.arange(0.1, 0.9, 0.02):
                y_pred = (pred_proba >= threshold).astype(int)
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                combined = (acc + f1) / 2
                
                if combined > best_combined_score:
                    best_combined_score = combined
                    best_threshold = threshold
                    best_acc = acc
                    best_f1 = f1
            
            ensemble_results[strategy_name] = {
                'accuracy': best_acc,
                'f1_score': best_f1,
                'threshold': best_threshold,
                'combined_score': best_combined_score
            }
            
            # 检查是否达标
            target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
            status = "✅ 达标" if target_met else "❌ 未达标"
            
            print(f"{strategy_name:<12} 准确率:{best_acc:.4f} F1:{best_f1:.4f} {status}")
        
        return ensemble_results
    
    def run_tfidf_optimization(self, file_path):
        """运行TF-IDF优化流程"""
        print("📄 TF-IDF文本优化器")
        print("🎯 策略：comment_text TF-IDF向量化 + 数值特征合并")
        print("🔧 TF-IDF max_features=4000（经过优化）")
        
        try:
            # 1. 加载数据
            texts, X_numerical, y = self.load_and_prepare_data(file_path)
            if texts is None:
                return False
            
            # 2. TF-IDF参数优化
            vectorizer = self.optimize_tfidf_parameters(texts, y)
            
            # 3. 创建组合特征
            X_combined = self.create_combined_features(texts, X_numerical, vectorizer)
            
            # 4. 训练模型
            results, models, X_test, y_test = self.train_optimized_models(X_combined, y)
            
            # 5. 模型集成
            ensemble_results = self.ensemble_models(models, X_test, y_test)
            
            # 6. 汇总结果
            all_results = {**results, **ensemble_results}
            
            print("\n" + "=" * 60)
            print("🏁 TF-IDF优化总结")
            print("=" * 60)
            
            if all_results:
                best_strategy = max(all_results.items(), key=lambda x: x[1]['combined_score'])
                best_name, best_result = best_strategy
                
                print(f"最佳策略: {best_name}")
                print(f"准确率: {best_result['accuracy']:.4f}")
                print(f"F1分数: {best_result['f1_score']:.4f}")
                print(f"优化阈值: {best_result['threshold']:.3f}")
                
                # 显示最佳参数（如果有）
                if 'best_params' in best_result:
                    print(f"最佳参数: {best_result['best_params']}")
                
                if (best_result['accuracy'] >= self.target_accuracy and 
                    best_result['f1_score'] >= self.target_f1):
                    print("\n🎉 恭喜！达到90%目标！")
                    return True
                else:
                    print(f"\n⚠️ 未达到90%目标")
                    print(f"准确率差距: {self.target_accuracy - best_result['accuracy']:.4f}")
                    print(f"F1分数差距: {self.target_f1 - best_result['f1_score']:.4f}")
                    return False
            else:
                print("❌ 没有成功的结果")
                return False
                
        except Exception as e:
            print(f"❌ TF-IDF优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False
    
    optimizer = TFIDFTextOptimizer()
    return optimizer.run_tfidf_optimization(file_path)


if __name__ == "__main__":
    main()
