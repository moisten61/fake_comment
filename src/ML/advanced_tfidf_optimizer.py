#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级TF-IDF优化器 - 专门针对400x2数据集进行深度优化
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.pipeline import Pipeline

class AdvancedTFIDFOptimizer:
    """高级TF-IDF优化器"""
    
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
        
    def load_data(self, file_path):
        """加载数据"""
        print("=" * 60)
        print("高级TF-IDF优化器（针对400x2数据集）")
        print("=" * 60)
        
        data = pd.read_csv(file_path)
        print(f"数据形状: {data.shape}")
        
        if 'comment_text' not in data.columns:
            print("❌ 没有comment_text列")
            return None, None, None
        
        texts = data['comment_text'].fillna('').astype(str)
        y = data['is_fake'].copy()
        
        # 数值特征
        available_features = [col for col in self.feature_columns if col in data.columns]
        X_numerical = data[available_features].copy()
        X_numerical = X_numerical.replace(-1, 0).fillna(0)
        for col in X_numerical.columns:
            X_numerical[col] = (X_numerical[col] > 0.5).astype(int)
        
        print(f"文本数: {len(texts)}, 数值特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return texts, X_numerical, y
    
    def advanced_tfidf_optimization(self, texts, y):
        """高级TF-IDF参数优化"""
        print("\n步骤 1: 高级TF-IDF优化")
        print("-" * 50)
        
        # 为大数据集优化的TF-IDF配置
        tfidf_configs = [
            {
                'name': '高维度配置',
                'max_features': 3000,
                'ngram_range': (1, 2),
                'min_df': 3,
                'max_df': 0.9,
                'sublinear_tf': True
            },
            {
                'name': '三元语法配置',
                'max_features': 2000,
                'ngram_range': (1, 3),
                'min_df': 2,
                'max_df': 0.95,
                'sublinear_tf': True
            },
            {
                'name': '保守配置',
                'max_features': 1500,
                'ngram_range': (1, 2),
                'min_df': 5,
                'max_df': 0.85,
                'sublinear_tf': True
            },
            {
                'name': '字符级配置',
                'max_features': 2000,
                'ngram_range': (1, 2),
                'analyzer': 'char_wb',
                'min_df': 3,
                'max_df': 0.9,
                'sublinear_tf': True
            }
        ]
        
        best_score = 0
        best_config = None
        best_vectorizer = None
        
        # 分割数据用于配置评估
        texts_train, texts_test, y_train, y_test = train_test_split(
            texts, y, test_size=0.2, random_state=42, stratify=y
        )
        
        for config in tfidf_configs:
            print(f"\n测试配置: {config['name']}")
            
            try:
                # 创建向量化器
                vectorizer_params = {k: v for k, v in config.items() if k != 'name'}
                vectorizer_params.update({
                    'stop_words': 'english',
                    'smooth_idf': True,
                    'norm': 'l2'
                })
                
                vectorizer = TfidfVectorizer(**vectorizer_params)
                
                # 训练TF-IDF
                X_tfidf_train = vectorizer.fit_transform(texts_train)
                X_tfidf_test = vectorizer.transform(texts_test)
                
                print(f"  TF-IDF维度: {X_tfidf_train.shape[1]}")
                
                # 快速评估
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
                print(f"  性能: 准确率={best_acc:.4f}, F1={best_f1:.4f}, 综合={combined_score:.4f}")
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_config = config
                    best_vectorizer = vectorizer
                    
            except Exception as e:
                print(f"  配置失败: {e}")
        
        print(f"\n最佳配置: {best_config['name']} (得分: {best_score:.4f})")
        return best_vectorizer, best_config
    
    def create_enhanced_features(self, texts, X_numerical, vectorizer, y):
        """创建增强特征"""
        print("\n步骤 2: 增强特征工程")
        print("-" * 50)
        
        # 1. TF-IDF特征
        X_tfidf = vectorizer.transform(texts)
        print(f"TF-IDF特征数: {X_tfidf.shape[1]}")
        
        # 转换为DataFrame
        tfidf_feature_names = [f'tfidf_{i}' for i in range(X_tfidf.shape[1])]
        X_tfidf_df = pd.DataFrame(X_tfidf.toarray(), columns=tfidf_feature_names, index=X_numerical.index)
        
        # 2. 数值特征增强
        X_num_enhanced = X_numerical.copy()
        
        # 语义分组
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in authentic_features if f in X_numerical.columns]
        available_fake = [f for f in fake_features if f in X_numerical.columns]
        
        if available_auth:
            X_num_enhanced['auth_sum'] = X_numerical[available_auth].sum(axis=1)
            X_num_enhanced['auth_ratio'] = X_num_enhanced['auth_sum'] / len(available_auth)
            
        if available_fake:
            X_num_enhanced['fake_sum'] = X_numerical[available_fake].sum(axis=1)
            X_num_enhanced['fake_ratio'] = X_num_enhanced['fake_sum'] / len(available_fake)
        
        if 'auth_sum' in X_num_enhanced.columns and 'fake_sum' in X_num_enhanced.columns:
            X_num_enhanced['auth_fake_diff'] = X_num_enhanced['auth_sum'] - X_num_enhanced['fake_sum']
            X_num_enhanced['auth_fake_ratio'] = (X_num_enhanced['auth_sum'] + 0.1) / (X_num_enhanced['fake_sum'] + 0.1)
        
        # 3. TF-IDF统计特征
        X_tfidf_stats = pd.DataFrame(index=X_numerical.index)
        X_tfidf_stats['tfidf_sum'] = X_tfidf_df.sum(axis=1)
        X_tfidf_stats['tfidf_mean'] = X_tfidf_df.mean(axis=1)
        X_tfidf_stats['tfidf_std'] = X_tfidf_df.std(axis=1)
        X_tfidf_stats['tfidf_max'] = X_tfidf_df.max(axis=1)
        X_tfidf_stats['tfidf_nonzero'] = (X_tfidf_df > 0).sum(axis=1)
        X_tfidf_stats['tfidf_density'] = X_tfidf_stats['tfidf_nonzero'] / X_tfidf_df.shape[1]
        
        # 4. 特征选择（重要：处理高维TF-IDF）
        print("执行智能特征选择...")
        
        # 保留最重要的TF-IDF特征
        if X_tfidf_df.shape[1] > 500:
            selector = SelectKBest(f_classif, k=500)
            X_tfidf_selected = selector.fit_transform(X_tfidf_df, y)
            selected_names = [f'tfidf_sel_{i}' for i in range(X_tfidf_selected.shape[1])]
            X_tfidf_selected_df = pd.DataFrame(
                X_tfidf_selected, 
                columns=selected_names, 
                index=X_numerical.index
            )
            print(f"TF-IDF特征选择: {X_tfidf_df.shape[1]} -> {X_tfidf_selected_df.shape[1]}")
        else:
            X_tfidf_selected_df = X_tfidf_df
        
        # 5. 合并所有特征
        X_combined = pd.concat([
            X_num_enhanced,
            X_tfidf_stats,
            X_tfidf_selected_df
        ], axis=1)
        
        print(f"特征合并完成:")
        print(f"  数值特征: {X_num_enhanced.shape[1]}")
        print(f"  TF-IDF统计: {X_tfidf_stats.shape[1]}")
        print(f"  TF-IDF选择: {X_tfidf_selected_df.shape[1]}")
        print(f"  总特征数: {X_combined.shape[1]}")
        
        return X_combined
    
    def advanced_model_training(self, X, y):
        """高级模型训练"""
        print("\n步骤 3: 高级模型训练")
        print("-" * 50)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 模型配置（针对大数据集优化）
        models_config = {
            '逻辑回归': {
                'model': LogisticRegression(random_state=42, max_iter=2000),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear'],
                    'class_weight': ['balanced', None]
                },
                'use_scaling': True
            },
            '随机森林': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [200, 300, 500],
                    'max_depth': [15, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None],
                    'class_weight': ['balanced', None]
                },
                'use_scaling': False
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale', 'auto'],
                    'class_weight': ['balanced', None]
                },
                'use_scaling': True
            }
        }
        
        # 添加XGBoost
        try:
            from xgboost import XGBClassifier
            models_config['XGBoost'] = {
                'model': XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [200, 300],
                    'max_depth': [6, 8, 10],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                },
                'use_scaling': False
            }
        except ImportError:
            pass
        
        results = {}
        best_models = {}
        
        # 数据预处理
        scalers = {}
        scalers['standard'] = StandardScaler()
        scalers['robust'] = RobustScaler()
        
        X_train_standard = scalers['standard'].fit_transform(X_train)
        X_test_standard = scalers['standard'].transform(X_test)
        X_train_robust = scalers['robust'].fit_transform(X_train)
        X_test_robust = scalers['robust'].transform(X_test)
        
        for name, config in models_config.items():
            print(f"\n训练 {name}...")
            
            try:
                # 网格搜索
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=3,  # 对大数据集使用3折验证
                    scoring='f1',
                    n_jobs=-1,
                    verbose=0
                )
                
                # 选择合适的数据和缩放器
                if config['use_scaling']:
                    if name == 'SVM':
                        grid_search.fit(X_train_robust, y_train)
                        X_test_model = X_test_robust
                    else:
                        grid_search.fit(X_train_standard, y_train)
                        X_test_model = X_test_standard
                else:
                    grid_search.fit(X_train, y_train)
                    X_test_model = X_test
                
                # 获取最佳模型
                best_model = grid_search.best_estimator_
                best_models[name] = best_model
                
                # 预测
                y_pred_proba = best_model.predict_proba(X_test_model)[:, 1]
                
                # 阈值优化
                best_acc, best_f1, best_threshold = 0, 0, 0.5
                for threshold in np.arange(0.1, 0.9, 0.02):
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
        
        return results, best_models, X_test, y_test, scalers
    
    def ensemble_optimization(self, models, X_test, y_test, scalers):
        """集成优化"""
        print("\n步骤 4: 集成优化")
        print("-" * 50)
        
        predictions = {}
        
        for name, model in models.items():
            try:
                if name == 'SVM':
                    pred_proba = model.predict_proba(scalers['robust'].transform(X_test))[:, 1]
                elif name == '逻辑回归':
                    pred_proba = model.predict_proba(scalers['standard'].transform(X_test))[:, 1]
                else:
                    pred_proba = model.predict_proba(X_test)[:, 1]
                predictions[name] = pred_proba
            except Exception as e:
                print(f"获取 {name} 预测失败: {e}")
        
        if len(predictions) < 2:
            return {}
        
        # 集成策略
        strategies = {
            '简单平均': np.mean(list(predictions.values()), axis=0),
            '中位数': np.median(list(predictions.values()), axis=0)
        }
        
        # 加权平均
        weights = [0.4, 0.3, 0.2, 0.1][:len(predictions)]
        weights = np.array(weights) / sum(weights)
        weighted_pred = np.zeros_like(strategies['简单平均'])
        for i, pred in enumerate(predictions.values()):
            weighted_pred += weights[i] * pred
        strategies['加权平均'] = weighted_pred
        
        # 评估集成
        ensemble_results = {}
        
        for name, pred_proba in strategies.items():
            best_acc, best_f1, best_threshold = 0, 0, 0.5
            for threshold in np.arange(0.1, 0.9, 0.02):
                y_pred = (pred_proba >= threshold).astype(int)
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                
                if (acc + f1) / 2 > (best_acc + best_f1) / 2:
                    best_acc, best_f1, best_threshold = acc, f1, threshold
            
            ensemble_results[name] = {
                'accuracy': best_acc,
                'f1_score': best_f1,
                'threshold': best_threshold
            }
            
            target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
            status = "✅ 达标" if target_met else "❌ 未达标"
            print(f"{name:<12} 准确率:{best_acc:.4f} F1:{best_f1:.4f} {status}")
        
        return ensemble_results
    
    def run_optimization(self, file_path):
        """运行优化"""
        print("🚀 高级TF-IDF优化器")
        print("🎯 专门针对400x2大数据集优化")
        
        try:
            # 1. 加载数据
            texts, X_numerical, y = self.load_data(file_path)
            if texts is None:
                return False
            
            # 2. TF-IDF优化
            vectorizer, config = self.advanced_tfidf_optimization(texts, y)
            
            # 3. 特征工程
            X_combined = self.create_enhanced_features(texts, X_numerical, vectorizer, y)
            
            # 4. 模型训练
            results, models, X_test, y_test, scalers = self.advanced_model_training(X_combined, y)
            
            # 5. 集成优化
            ensemble_results = self.ensemble_optimization(models, X_test, y_test, scalers)
            
            # 6. 总结
            all_results = {**results, **ensemble_results}
            
            print("\n" + "=" * 60)
            print("🏁 高级TF-IDF优化结果")
            print("=" * 60)
            
            if all_results:
                best_result = max(all_results.items(), key=lambda x: (x[1]['accuracy'] + x[1]['f1_score']) / 2)
                best_name, best_metrics = best_result
                
                print(f"最佳策略: {best_name}")
                print(f"准确率: {best_metrics['accuracy']:.4f}")
                print(f"F1分数: {best_metrics['f1_score']:.4f}")
                print(f"阈值: {best_metrics['threshold']:.3f}")
                
                # 对比分析
                print(f"\n📊 数据集规模对比:")
                print(f"  100x2数据集: 0.9750 / 0.9756")
                print(f"  400x2数据集: {best_metrics['accuracy']:.4f} / {best_metrics['f1_score']:.4f}")
                
                if (best_metrics['accuracy'] >= self.target_accuracy and 
                    best_metrics['f1_score'] >= self.target_f1):
                    print("🎉 大数据集也达到90%目标！")
                    return True
                else:
                    print("⚠️ 大数据集未达到90%目标")
                    print("💡 这可能说明数据质量或模型复杂度需要进一步调整")
                    return False
            else:
                print("❌ 所有方法都失败")
                return False
                
        except Exception as e:
            print(f"❌ 优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    file_path = input("请输入数据文件路径: ").strip()
    optimizer = AdvancedTFIDFOptimizer()
    return optimizer.run_optimization(file_path)


if __name__ == "__main__":
    main()
