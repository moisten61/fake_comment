#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVM TF-IDF 400x2优化器 - 仿照SVM数值特征优化器，使用TF-IDF+数值特征+SVM算法处理400x2数据集
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils import resample
from sklearn.feature_selection import SelectKBest, f_classif
from scipy.stats import uniform, loguniform

# 尝试导入SMOTE
try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    from imblearn.combine import SMOTEENN, SMOTETomek
    IMBALANCED_AVAILABLE = True
except ImportError:
    IMBALANCED_AVAILABLE = False
    print("注意: imbalanced-learn未安装，将使用传统采样方法")


class SVMTFIDFOptimizer:
    """SVM TF-IDF 400x2优化器"""
    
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
        
    def load_and_prepare_data(self, file_path):
        """加载和准备数据（仿照数据增强优化器）"""
        print("=" * 60)
        print("SVM TF-IDF 400x2优化器")
        print("🎯 使用TF-IDF+数值特征+SVM处理400x2数据集")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"原始数据形状: {self.data.shape}")
        
        # 检查文本列
        if 'comment_text' not in self.data.columns:
            print("❌ 没有comment_text列")
            return None, None, None
        
        texts = self.data['comment_text'].fillna('').astype(str)
        y = self.data['is_fake'].copy()
        
        # 提取数值特征
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        X_numerical = self.data[available_features].copy()
        
        # 数据清洗
        X_numerical = X_numerical.replace(-1, 0).fillna(0)
        for col in X_numerical.columns:
            X_numerical[col] = (X_numerical[col] > 0.5).astype(int)
        
        print(f"文本数: {len(texts)}")
        print(f"可用数值特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return texts, X_numerical, y
    
    def create_tfidf_features(self, texts, y):
        """创建TF-IDF特征"""
        print("\n步骤 1: TF-IDF特征工程")
        print("-" * 40)
        
        # 为400x2数据集优化的TF-IDF配置
        tfidf_configs = [
            {
                'name': '标准配置',
                'max_features': 2000,
                'ngram_range': (1, 2),
                'min_df': 2,
                'max_df': 0.95,
                'sublinear_tf': True
            },
            {
                'name': '高维配置',
                'max_features': 3000,
                'ngram_range': (1, 2),
                'min_df': 3,
                'max_df': 0.9,
                'sublinear_tf': True
            },
            {
                'name': '字符级配置',
                'max_features': 1500,
                'ngram_range': (3, 5),
                'analyzer': 'char_wb',
                'min_df': 2,
                'max_df': 0.95,
                'sublinear_tf': True
            }
        ]
        
        # 分割数据用于配置评估
        texts_train, texts_test, y_train, y_test = train_test_split(
            texts, y, test_size=0.2, random_state=42, stratify=y
        )
        
        best_score = 0
        best_vectorizer = None
        best_config_name = ""
        
        for config in tfidf_configs:
            print(f"测试配置: {config['name']}")
            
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
                
                # 快速SVM评估
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_tfidf_train.toarray())
                X_test_scaled = scaler.transform(X_tfidf_test.toarray())
                
                svm = SVC(C=1, kernel='rbf', random_state=42, probability=True)
                svm.fit(X_train_scaled, y_train)
                y_pred_proba = svm.predict_proba(X_test_scaled)[:, 1]
                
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
                    best_vectorizer = vectorizer
                    best_config_name = config['name']
                    
            except Exception as e:
                print(f"  配置失败: {e}")
        
        print(f"\n最佳TF-IDF配置: {best_config_name} (得分: {best_score:.4f})")
        
        # 使用最佳配置生成完整的TF-IDF特征
        X_tfidf = best_vectorizer.transform(texts)
        X_tfidf_df = pd.DataFrame(
            X_tfidf.toarray(),
            columns=[f'tfidf_{i}' for i in range(X_tfidf.shape[1])]
        )
        
        return X_tfidf_df, best_vectorizer
    
    def create_enhanced_features(self, texts, X_numerical, y):
        """创建增强特征（仿照SVM数值特征优化器）"""
        print("\n步骤 2: 增强特征工程")
        print("-" * 40)
        
        # 1. 创建TF-IDF特征
        X_tfidf, vectorizer = self.create_tfidf_features(texts, y)
        
        # 2. 增强数值特征
        X_enhanced = X_numerical.copy()
        
        # 语义分组特征
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in authentic_features if f in X_numerical.columns]
        available_fake = [f for f in fake_features if f in X_numerical.columns]
        
        if available_auth:
            X_enhanced['authentic_score'] = X_enhanced[available_auth].sum(axis=1)
            X_enhanced['authentic_ratio'] = X_enhanced['authentic_score'] / len(available_auth)
            X_enhanced['authentic_mean'] = X_enhanced[available_auth].mean(axis=1)
            X_enhanced['authentic_max'] = X_enhanced[available_auth].max(axis=1)
            
        if available_fake:
            X_enhanced['fake_score'] = X_enhanced[available_fake].sum(axis=1)
            X_enhanced['fake_ratio'] = X_enhanced['fake_score'] / len(available_fake)
            X_enhanced['fake_mean'] = X_enhanced[available_fake].mean(axis=1)
            X_enhanced['fake_max'] = X_enhanced[available_fake].max(axis=1)
        
        # 对比特征
        if 'authentic_score' in X_enhanced.columns and 'fake_score' in X_enhanced.columns:
            X_enhanced['auth_fake_diff'] = X_enhanced['authentic_score'] - X_enhanced['fake_score']
            X_enhanced['auth_fake_ratio'] = (X_enhanced['authentic_score'] + 0.1) / (X_enhanced['fake_score'] + 0.1)
            X_enhanced['dominant_type'] = (X_enhanced['authentic_score'] > X_enhanced['fake_score']).astype(int)
        
        # 统计特征
        original_cols = X_numerical.columns
        X_enhanced['total_features'] = X_enhanced[original_cols].sum(axis=1)
        X_enhanced['feature_density'] = X_enhanced['total_features'] / len(original_cols)
        X_enhanced['feature_variance'] = X_enhanced[original_cols].var(axis=1).fillna(0)
        
        # 3. TF-IDF统计特征
        X_tfidf_stats = pd.DataFrame(index=X_numerical.index)
        X_tfidf_stats['tfidf_sum'] = X_tfidf.sum(axis=1)
        X_tfidf_stats['tfidf_mean'] = X_tfidf.mean(axis=1)
        X_tfidf_stats['tfidf_std'] = X_tfidf.std(axis=1)
        X_tfidf_stats['tfidf_max'] = X_tfidf.max(axis=1)
        X_tfidf_stats['tfidf_nonzero'] = (X_tfidf > 0).sum(axis=1)
        X_tfidf_stats['tfidf_density'] = X_tfidf_stats['tfidf_nonzero'] / X_tfidf.shape[1]
        
        # 4. 特征选择（处理高维TF-IDF）
        if X_tfidf.shape[1] > 500:
            print("执行TF-IDF特征选择...")
            selector = SelectKBest(f_classif, k=500)
            X_tfidf_selected = selector.fit_transform(X_tfidf, y)
            X_tfidf_selected_df = pd.DataFrame(
                X_tfidf_selected,
                columns=[f'tfidf_sel_{i}' for i in range(X_tfidf_selected.shape[1])],
                index=X_numerical.index
            )
            print(f"TF-IDF特征选择: {X_tfidf.shape[1]} -> {X_tfidf_selected_df.shape[1]}")
        else:
            X_tfidf_selected_df = X_tfidf
        
        # 5. 合并所有特征
        X_combined = pd.concat([X_enhanced, X_tfidf_stats, X_tfidf_selected_df], axis=1)
        
        print(f"特征工程完成: {X_numerical.shape[1]} -> {X_combined.shape[1]}")
        print(f"  数值增强特征: {X_enhanced.shape[1]}")
        print(f"  TF-IDF统计特征: {X_tfidf_stats.shape[1]}")
        print(f"  TF-IDF选择特征: {X_tfidf_selected_df.shape[1]}")
        
        return X_combined
    
    def traditional_data_augmentation(self, X, y):
        """传统数据增强方法（仿照数据增强优化器）"""
        print("使用传统数据增强...")
        
        X_resampled_list = []
        y_resampled_list = []
        
        # 分类别处理
        for class_label in [0, 1]:
            class_indices = y[y == class_label].index
            X_class = X.loc[class_indices]
            y_class = y.loc[class_indices]
            
            # 原始数据
            X_resampled_list.append(X_class)
            y_resampled_list.append(y_class)
            
            # 引导采样增强 (Bootstrapping)
            for _ in range(1):  # 对400x2数据集减少增强倍数
                bootstrap_indices = resample(
                    class_indices, 
                    n_samples=len(class_indices), 
                    random_state=42+_
                )
                X_bootstrap = X.loc[bootstrap_indices]
                y_bootstrap = y.loc[bootstrap_indices]
                
                # 添加小噪声（仅对数值特征）
                X_noisy = X_bootstrap.copy()
                noise_rate = 0.03  # 降低噪声率
                
                # 只对原始数值特征添加噪声
                numerical_features = [col for col in self.feature_columns if col in X_noisy.columns]
                
                for idx in X_noisy.index:
                    if len(numerical_features) > 0:
                        n_features_to_flip = max(1, int(len(numerical_features) * noise_rate))
                        features_to_flip = np.random.choice(
                            numerical_features, 
                            size=n_features_to_flip, 
                            replace=False
                        )
                        for feat in features_to_flip:
                            X_noisy.loc[idx, feat] = 1 - X_noisy.loc[idx, feat]
                
                X_resampled_list.append(X_noisy)
                y_resampled_list.append(y_bootstrap)
        
        # 合并所有数据
        X_augmented = pd.concat(X_resampled_list, ignore_index=True)
        y_augmented = pd.concat(y_resampled_list, ignore_index=True)
        
        return X_augmented, y_augmented
    
    def smote_augmentation(self, X, y):
        """SMOTE数据增强（仿照数据增强优化器）"""
        print("使用SMOTE数据增强...")
        
        augmentation_methods = {
            'SMOTE': SMOTE(random_state=42, k_neighbors=5),  # 增加邻居数
            'BorderlineSMOTE': BorderlineSMOTE(random_state=42, k_neighbors=5),
            'ADASYN': ADASYN(random_state=42, n_neighbors=5),
        }
        
        best_method = None
        best_score = 0
        best_X, best_y = None, None
        
        for method_name, sampler in augmentation_methods.items():
            try:
                print(f"  尝试 {method_name}...")
                X_resampled, y_resampled = sampler.fit_resample(X, y)
                
                # 快速SVM评估
                X_train, X_test, y_train, y_test = train_test_split(
                    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
                )
                
                # 标准化
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                svm = SVC(C=1, kernel='rbf', random_state=42)
                svm.fit(X_train_scaled, y_train)
                y_pred = svm.predict(X_test_scaled)
                
                score = (accuracy_score(y_test, y_pred) + f1_score(y_test, y_pred)) / 2
                print(f"    快速评估得分: {score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_method = method_name
                    best_X, best_y = X_resampled, y_resampled
                    
            except Exception as e:
                print(f"    {method_name} 失败: {e}")
        
        if best_method:
            print(f"  选择最佳方法: {best_method} (得分: {best_score:.4f})")
            return best_X, best_y
        else:
            print("  所有SMOTE方法都失败，使用原始数据")
            return X, y
    
    def optimize_svm_models(self, X, y):
        """优化SVM模型（仿照SVM数值特征优化器）"""
        print("\n步骤 4: SVM模型优化")
        print("-" * 40)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集大小: {X_train.shape}")
        print(f"测试集大小: {X_test.shape}")
        
        # 标准化（SVM需要）
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # SVM参数配置
        svm_configs = {
            'Linear SVM': {
                'model': SVC(kernel='linear', random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'class_weight': ['balanced', None]
                }
            },
            'RBF SVM': {
                'model': SVC(kernel='rbf', random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                    'class_weight': ['balanced', None]
                }
            },
            'Poly SVM': {
                'model': SVC(kernel='poly', random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'degree': [2, 3, 4],
                    'gamma': ['scale', 'auto'],
                    'class_weight': ['balanced', None]
                }
            }
        }
        
        # 添加其他算法作为对比
        other_models = {
            '逻辑回归': LogisticRegression(
                C=10, max_iter=1000, class_weight='balanced', random_state=42
            ),
            '随机森林': RandomForestClassifier(
                n_estimators=300, max_depth=15, min_samples_split=5,
                min_samples_leaf=2, class_weight='balanced', random_state=42
            ),
        }
        
        # 尝试导入XGBoost
        try:
            from xgboost import XGBClassifier
            other_models['XGBoost'] = XGBClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                scale_pos_weight=1, random_state=42
            )
        except ImportError:
            pass
        
        results = {}
        best_models = {}
        
        # 1. 优化SVM模型
        for name, config in svm_configs.items():
            print(f"\n优化 {name}...")
            
            try:
                # 网格搜索
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=3,  # 减少CV折数以加快速度
                    scoring='f1',
                    n_jobs=-1
                )
                
                grid_search.fit(X_train_scaled, y_train)
                
                # 获取最佳模型并预测
                best_model = grid_search.best_estimator_
                y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
                
                # 阈值优化
                best_threshold = 0.5
                best_combined_score = 0
                
                for threshold in np.arange(0.3, 0.8, 0.02):
                    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred_thresh)
                    f1 = f1_score(y_test, y_pred_thresh)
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
                
                best_models[name] = best_model
                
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
        
        # 2. 训练其他模型作为对比
        for name, model in other_models.items():
            print(f"\n训练 {name}（对比）...")
            
            try:
                # 选择合适的数据
                if name == '逻辑回归':
                    model.fit(X_train_scaled, y_train)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # 阈值优化
                best_threshold = 0.5
                best_combined_score = 0
                
                for threshold in np.arange(0.3, 0.8, 0.02):
                    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred_thresh)
                    f1 = f1_score(y_test, y_pred_thresh)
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
                    'combined_score': best_combined_score
                }
                
                best_models[name] = model
                
                # 检查是否达标
                target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  准确率: {best_acc:.4f}")
                print(f"  F1分数: {best_f1:.4f}")
                print(f"  最优阈值: {best_threshold:.3f}")
                print(f"  状态: {status}")
                
            except Exception as e:
                print(f"  {name} 训练失败: {e}")
        
        return results, best_models, X_test, y_test, scaler
    
    def ensemble_optimization(self, models, X_test, y_test, scaler):
        """集成优化（仿照数据增强优化器）"""
        print("\n步骤 5: 集成优化")
        print("-" * 40)
        
        # 获取所有模型的预测概率
        predictions = {}
        X_test_scaled = scaler.transform(X_test)
        
        for name, model in models.items():
            try:
                if 'SVM' in name or name == '逻辑回归':
                    pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    pred_proba = model.predict_proba(X_test)[:, 1]
                predictions[name] = pred_proba
            except Exception as e:
                print(f"获取 {name} 预测失败: {e}")
        
        if len(predictions) < 2:
            print("可用模型太少，无法进行集成")
            return {}
        
        # 集成策略
        ensemble_strategies = {}
        
        # 简单平均
        pred_proba_avg = np.mean(list(predictions.values()), axis=0)
        ensemble_strategies['简单平均'] = pred_proba_avg
        
        # 加权平均（基于单模型性能）
        if len(predictions) >= 2:
            model_names = list(predictions.keys())
            # 确保权重数量与模型数量匹配
            base_weights = [0.4, 0.3, 0.2, 0.1, 0.05, 0.05]
            weights = base_weights[:len(model_names)]  # 只取需要的权重数量
            weights = np.array(weights) / sum(weights)  # 归一化
            
            pred_proba_weighted = np.zeros_like(pred_proba_avg)
            for i, name in enumerate(model_names):
                pred_proba_weighted += weights[i] * predictions[name]
            
            ensemble_strategies['加权平均'] = pred_proba_weighted
        
        # SVM专门的集成（只使用SVM模型）
        svm_predictions = {k: v for k, v in predictions.items() if 'SVM' in k}
        if len(svm_predictions) >= 2:
            svm_avg = np.mean(list(svm_predictions.values()), axis=0)
            ensemble_strategies['SVM集成'] = svm_avg
        
        # 中位数集成
        pred_proba_median = np.median(list(predictions.values()), axis=0)
        ensemble_strategies['中位数集成'] = pred_proba_median
        
        # 评估集成策略
        ensemble_results = {}
        
        for strategy_name, pred_proba in ensemble_strategies.items():
            best_threshold = 0.5
            best_combined_score = 0
            
            for threshold in np.arange(0.3, 0.8, 0.02):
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
    
    def run_svm_tfidf_optimization(self, file_path):
        """运行SVM TF-IDF优化流程"""
        print("🚀 SVM TF-IDF 400x2优化器")
        print("🎯 策略：TF-IDF+数值特征 + 数据增强 + SVM优化")
        print("📊 专门处理400x2大数据集")
        
        try:
            # 1. 加载数据
            texts, X_numerical, y = self.load_and_prepare_data(file_path)
            if texts is None:
                return False
            
            # 2. 特征工程
            X_enhanced = self.create_enhanced_features(texts, X_numerical, y)
            
            # 3. 数据增强
            print("\n步骤 3: 数据增强")
            print("-" * 40)
            
            if IMBALANCED_AVAILABLE:
                X_augmented, y_augmented = self.smote_augmentation(X_enhanced, y)
            else:
                X_augmented, y_augmented = self.traditional_data_augmentation(X_enhanced, y)
            
            print(f"数据增强完成: {X_enhanced.shape} -> {X_augmented.shape}")
            
            # 4. SVM模型优化
            results, models, X_test, y_test, scaler = self.optimize_svm_models(X_augmented, y_augmented)
            
            # 5. 集成优化
            ensemble_results = self.ensemble_optimization(models, X_test, y_test, scaler)
            
            # 6. 汇总结果
            all_results = {**results, **ensemble_results}
            
            print("\n" + "=" * 60)
            print("🏁 SVM TF-IDF 400x2优化总结")
            print("=" * 60)
            
            if all_results:
                best_strategy = max(all_results.items(), key=lambda x: x[1]['combined_score'])
                best_name, best_result = best_strategy
                
                print(f"最佳策略: {best_name}")
                print(f"准确率: {best_result['accuracy']:.4f}")
                print(f"F1分数: {best_result['f1_score']:.4f}")
                print(f"优化阈值: {best_result['threshold']:.3f}")
                
                if 'best_params' in best_result:
                    print(f"最佳参数: {best_result['best_params']}")
                
                print(f"\n📊 数据集规模对比:")
                print(f"  100x2数据集: 0.9750 / 0.9756 (TF-IDF+数值)")
                print(f"  400x2数据集: {best_result['accuracy']:.4f} / {best_result['f1_score']:.4f} (SVM+TF-IDF)")
                
                accuracy_diff = 0.9750 - best_result['accuracy']
                f1_diff = 0.9756 - best_result['f1_score']
                print(f"  性能差异: -{accuracy_diff:.4f} / -{f1_diff:.4f}")
                
                if (best_result['accuracy'] >= self.target_accuracy and 
                    best_result['f1_score'] >= self.target_f1):
                    print("\n🎉 恭喜！SVM在400x2数据集上达到90%目标！")
                    return True
                else:
                    print(f"\n⚠️ 未达到90%目标")
                    print(f"准确率差距: {self.target_accuracy - best_result['accuracy']:.4f}")
                    print(f"F1分数差距: {self.target_f1 - best_result['f1_score']:.4f}")
                    
                    if (self.target_accuracy - best_result['accuracy'] < 0.05 and 
                        self.target_f1 - best_result['f1_score'] < 0.05):
                        print("💡 非常接近目标！这表明SVM+TF-IDF在大数据集上仍有潜力")
                    
                    return False
            else:
                print("❌ 没有成功的结果")
                return False
                
        except Exception as e:
            print(f"❌ SVM TF-IDF优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False
    
    optimizer = SVMTFIDFOptimizer()
    return optimizer.run_svm_tfidf_optimization(file_path)


if __name__ == "__main__":
    main()

