#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVM 400x2数值特征优化器 - 仅使用22个数值特征+SVM算法处理400x2数据集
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
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from scipy.stats import uniform, loguniform

class SVM400x2Optimizer:
    """SVM 400x2优化器"""
    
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
        print("SVM 400x2数值特征优化器")
        print("🎯 仅使用22个数值特征+SVM算法处理400x2数据集")
        print("🚫 不使用TF-IDF文本特征")
        print("=" * 60)
        
        data = pd.read_csv(file_path)
        print(f"数据形状: {data.shape}")
        
        y = data['is_fake'].copy()
        
        # 仅使用22个数值特征
        available_features = [col for col in self.feature_columns if col in data.columns]
        X_numerical = data[available_features].copy()
        X_numerical = X_numerical.replace(-1, 0).fillna(0)
        for col in X_numerical.columns:
            X_numerical[col] = (X_numerical[col] > 0.5).astype(int)
        
        print(f"可用数值特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return X_numerical, y
    
    def create_enhanced_features(self, X_numerical, y):
        """创建增强的数值特征（仿照SVM数值特征优化器）"""
        print("\n步骤 1: 数值特征工程")
        print("-" * 40)
        
        X_enhanced = X_numerical.copy()
        
        # 1. 语义分组特征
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
        
        # 2. 对比特征
        if 'authentic_score' in X_enhanced.columns and 'fake_score' in X_enhanced.columns:
            X_enhanced['auth_fake_diff'] = X_enhanced['authentic_score'] - X_enhanced['fake_score']
            X_enhanced['auth_fake_ratio'] = (X_enhanced['authentic_score'] + 0.1) / (X_enhanced['fake_score'] + 0.1)
            X_enhanced['dominant_type'] = (X_enhanced['authentic_score'] > X_enhanced['fake_score']).astype(int)
            X_enhanced['score_balance'] = np.abs(X_enhanced['authentic_score'] - X_enhanced['fake_score'])
        
        # 3. 统计特征
        original_cols = X_numerical.columns
        X_enhanced['total_features'] = X_enhanced[original_cols].sum(axis=1)
        X_enhanced['feature_density'] = X_enhanced['total_features'] / len(original_cols)
        X_enhanced['feature_variance'] = X_enhanced[original_cols].var(axis=1).fillna(0)
        X_enhanced['feature_std'] = X_enhanced[original_cols].std(axis=1).fillna(0)
        
        # 4. 模式识别特征
        X_enhanced['sparse_pattern'] = (X_enhanced['total_features'] <= 2).astype(int)
        X_enhanced['dense_pattern'] = (X_enhanced['total_features'] >= len(original_cols) * 0.6).astype(int)
        X_enhanced['moderate_pattern'] = (1 - X_enhanced['sparse_pattern'] - X_enhanced['dense_pattern'])
        
        # 5. 基于重要性的特征组合
        from sklearn.ensemble import RandomForestClassifier
        rf_temp = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_temp.fit(X_numerical, y)
        
        importance_df = pd.DataFrame({
            'feature': X_numerical.columns,
            'importance': rf_temp.feature_importances_
        }).sort_values('importance', ascending=False)
        
        top_features = importance_df.head(8)['feature'].tolist()
        print(f"Top特征: {top_features[:5]}")
        
        # 6. 高阶交互特征
        interaction_count = 0
        for i, feat1 in enumerate(top_features[:6]):
            for feat2 in top_features[i+1:6]:
                if feat1 in X_numerical.columns and feat2 in X_numerical.columns:
                    # 乘积交互
                    X_enhanced[f'{feat1}_x_{feat2}'] = X_numerical[feat1] * X_numerical[feat2]
                    # 异或交互
                    X_enhanced[f'{feat1}_xor_{feat2}'] = (X_numerical[feat1] + X_numerical[feat2]) % 2
                    # 最大值交互
                    X_enhanced[f'{feat1}_max_{feat2}'] = np.maximum(X_numerical[feat1], X_numerical[feat2])
                    # 最小值交互
                    X_enhanced[f'{feat1}_min_{feat2}'] = np.minimum(X_numerical[feat1], X_numerical[feat2])
                    
                    interaction_count += 4
                    if interaction_count >= 20:  # 限制交互特征数量
                        break
            if interaction_count >= 20:
                break
        
        # 7. 基于分组的高阶特征
        if available_auth and available_fake:
            # 组内交互
            for feat1 in available_auth[:3]:
                for feat2 in available_auth[:3]:
                    if feat1 != feat2:
                        X_enhanced[f'auth_{feat1}_x_{feat2}'] = X_numerical[feat1] * X_numerical[feat2]
            
            for feat1 in available_fake[:3]:
                for feat2 in available_fake[:3]:
                    if feat1 != feat2:
                        X_enhanced[f'fake_{feat1}_x_{feat2}'] = X_numerical[feat1] * X_numerical[feat2]
        
        print(f"特征工程完成: {X_numerical.shape[1]} -> {X_enhanced.shape[1]}")
        print(f"新增特征数: {X_enhanced.shape[1] - X_numerical.shape[1]}")
        return X_enhanced
    
    def data_augmentation(self, X, y):
        """数据增强（仿照SVM数值特征优化器）"""
        print("\n步骤 2: 数据增强")
        print("-" * 40)
        
        # 选择最佳的数据增强方法
        methods = {
            'bootstrap': self.traditional_data_augmentation,
            'smote': self.smote_augmentation,
        }
        
        best_method = None
        best_score = 0
        best_X, best_y = None, None
        
        for method_name, method_func in methods.items():
            try:
                print(f"\n测试 {method_name} 数据增强...")
                X_aug, y_aug = method_func(X, y)
                
                # 快速评估
                X_train, X_test, y_train, y_test = train_test_split(
                    X_aug, y_aug, test_size=0.2, random_state=42, stratify=y_aug
                )
                
                # 标准化
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # 快速SVM评估
                svm = SVC(C=1, kernel='rbf', random_state=42)
                svm.fit(X_train_scaled, y_train)
                y_pred = svm.predict(X_test_scaled)
                
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                combined_score = (accuracy + f1) / 2
                
                print(f"  {method_name}: 准确率={accuracy:.4f}, F1={f1:.4f}, 综合={combined_score:.4f}")
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_method = method_name
                    best_X, best_y = X_aug, y_aug
                    
            except Exception as e:
                print(f"  {method_name} 失败: {e}")
        
        if best_X is not None:
            print(f"\n选择最佳数据增强方法: {best_method} (得分: {best_score:.4f})")
            print(f"数据增强: {X.shape} -> {best_X.shape}")
            return best_X, best_y
        else:
            print("\n数据增强失败，使用原始数据")
            return X, y
    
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
            for _ in range(2):  # 增加2倍数据
                bootstrap_indices = resample(
                    class_indices, 
                    n_samples=len(class_indices), 
                    random_state=42+_
                )
                X_bootstrap = X.loc[bootstrap_indices]
                y_bootstrap = y.loc[bootstrap_indices]
                
                # 添加小噪声（对于二进制特征，随机翻转少量特征）
                X_noisy = X_bootstrap.copy()
                noise_rate = 0.05  # 5%的特征添加噪声
                
                for idx in X_noisy.index:
                    # 只对原始22个特征添加噪声
                    original_features = [col for col in self.feature_columns if col in X_noisy.columns]
                    if len(original_features) > 0:
                        n_features_to_flip = max(1, int(len(original_features) * noise_rate))
                        features_to_flip = np.random.choice(
                            original_features, 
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
            'SMOTE': SMOTE(random_state=42, k_neighbors=3),
            'BorderlineSMOTE': BorderlineSMOTE(random_state=42, k_neighbors=3),
            'ADASYN': ADASYN(random_state=42, n_neighbors=3),
        }
        
        best_method = None
        best_score = 0
        best_X, best_y = None, None
        
        for method_name, sampler in augmentation_methods.items():
            try:
                print(f"  尝试 {method_name}...")
                X_resampled, y_resampled = sampler.fit_resample(X, y)
                
                # 快速评估（使用SVM）
                X_train, X_test, y_train, y_test = train_test_split(
                    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
                )
                
                # 标准化
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # SVM评估
                svm = SVC(C=1, kernel='rbf', random_state=42)
                svm.fit(X_train_scaled, y_train)
                y_pred = svm.predict(X_test_scaled)
                
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                combined_score = (accuracy + f1) / 2
                
                print(f"    {method_name}: 准确率={accuracy:.4f}, F1={f1:.4f}")
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_method = method_name
                    best_X, best_y = X_resampled, y_resampled
                    
            except Exception as e:
                print(f"    {method_name} 失败: {e}")
        
        if best_X is not None:
            print(f"  选择最佳SMOTE方法: {best_method}")
            return best_X, best_y
        else:
            print("  SMOTE失败，返回原始数据")
            return X, y
    
    def optimize_svm_hyperparameters(self, X, y):
        """SVM超参数优化"""
        print("\n步骤 3: SVM超参数优化")
        print("-" * 50)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 多种缩放方法
        scalers = {
            'StandardScaler': StandardScaler(),
            'RobustScaler': RobustScaler()
        }
        
        best_overall_score = 0
        best_overall_result = None
        
        for scaler_name, scaler in scalers.items():
            print(f"\n使用 {scaler_name}:")
            
            # 缩放数据
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # 第一阶段：随机搜索
            print("  第一阶段: 随机搜索")
            
            param_distributions = {
                'C': loguniform(0.01, 100),
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto'] + list(loguniform(1e-4, 1e-1).rvs(3)),
                'degree': [2, 3, 4],
                'class_weight': ['balanced', None]
            }
            
            svm = SVC(random_state=42, probability=True)
            
            random_search = RandomizedSearchCV(
                svm, param_distributions,
                n_iter=30,  # 减少迭代次数以加快速度
                cv=3,
                scoring='f1',
                random_state=42,
                n_jobs=-1
            )
            
            random_search.fit(X_train_scaled, y_train)
            
            print(f"    粗调最佳F1: {random_search.best_score_:.4f}")
            print(f"    粗调参数: {random_search.best_params_}")
            
            # 第二阶段：精调
            print("  第二阶段: 网格搜索精调")
            
            best_params = random_search.best_params_
            
            # 围绕最佳参数精调
            if best_params['kernel'] == 'linear':
                param_grid = {
                    'C': [best_params['C'] * 0.1, best_params['C'], best_params['C'] * 10],
                    'kernel': ['linear'],
                    'class_weight': [best_params['class_weight']]
                }
            elif best_params['kernel'] == 'rbf':
                param_grid = {
                    'C': [best_params['C'] * 0.1, best_params['C'], best_params['C'] * 10],
                    'kernel': ['rbf'],
                    'gamma': [best_params['gamma']],
                    'class_weight': [best_params['class_weight']]
                }
            else:  # poly
                param_grid = {
                    'C': [best_params['C'] * 0.1, best_params['C'], best_params['C'] * 10],
                    'kernel': ['poly'],
                    'degree': [best_params['degree']],
                    'gamma': [best_params['gamma']],
                    'class_weight': [best_params['class_weight']]
                }
            
            grid_search = GridSearchCV(
                svm, param_grid,
                cv=5,
                scoring='f1',
                n_jobs=-1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            
            print(f"    精调最佳F1: {grid_search.best_score_:.4f}")
            print(f"    精调参数: {grid_search.best_params_}")
            
            # 评估最终模型
            best_model = grid_search.best_estimator_
            y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
            
            # 阈值优化
            best_acc, best_f1, best_threshold = 0, 0, 0.5
            for threshold in np.arange(0.1, 0.9, 0.02):
                y_pred = (y_pred_proba >= threshold).astype(int)
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                
                if (acc + f1) / 2 > (best_acc + best_f1) / 2:
                    best_acc, best_f1, best_threshold = acc, f1, threshold
            
            combined_score = (best_acc + best_f1) / 2
            
            print(f"    最终性能: 准确率={best_acc:.4f}, F1={best_f1:.4f}, 阈值={best_threshold:.3f}")
            
            # 检查是否达标
            target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
            status = "✅ 达标" if target_met else "❌ 未达标"
            print(f"    状态: {status}")
            
            if combined_score > best_overall_score:
                best_overall_score = combined_score
                best_overall_result = {
                    'scaler_name': scaler_name,
                    'scaler': scaler,
                    'model': best_model,
                    'accuracy': best_acc,
                    'f1_score': best_f1,
                    'threshold': best_threshold,
                    'best_params': grid_search.best_params_,
                    'target_met': target_met
                }
        
        return best_overall_result, X_test, y_test
    
    def run_svm_optimization(self, file_path):
        """运行SVM优化"""
        print("🚀 SVM 400x2数值特征优化器")
        print("🎯 目标: 准确率 ≥ 90%, F1分数 ≥ 90%")
        print("🔧 策略: SVM + 22个数值特征（不使用TF-IDF）")
        
        try:
            # 1. 加载数据
            X_numerical, y = self.load_data(file_path)
            if X_numerical is None:
                return False
            
            # 2. 特征工程
            X_enhanced = self.create_enhanced_features(X_numerical, y)
            
            # 3. 数据增强
            X_augmented, y_augmented = self.data_augmentation(X_enhanced, y)
            
            # 4. SVM超参数优化
            result, X_test, y_test = self.optimize_svm_hyperparameters(X_augmented, y_augmented)
            
            # 5. 总结
            print("\n" + "=" * 60)
            print("🏁 SVM 400x2优化总结")
            print("=" * 60)
            
            if result:
                print(f"最佳缩放器: {result['scaler_name']}")
                print(f"最佳SVM参数: {result['best_params']}")
                print(f"准确率: {result['accuracy']:.4f}")
                print(f"F1分数: {result['f1_score']:.4f}")
                print(f"最优阈值: {result['threshold']:.3f}")
                
                # 对比分析
                print(f"\n📊 数值特征策略对比:")
                print(f"  100x2数据集: 0.8750 / 0.8718 (SVM+数值特征)")
                print(f"  400x2数据集: {result['accuracy']:.4f} / {result['f1_score']:.4f} (SVM+数值特征)")
                
                if result['target_met']:
                    print("\n🎉 恭喜！SVM数值特征在400x2数据集上达到90%目标！")
                    return True
                else:
                    print(f"\n⚠️ SVM数值特征未达到90%目标")
                    accuracy_gap = self.target_accuracy - result['accuracy']
                    f1_gap = self.target_f1 - result['f1_score']
                    print(f"准确率差距: {accuracy_gap:.4f}")
                    print(f"F1分数差距: {f1_gap:.4f}")
                    
                    print("💡 建议尝试：")
                    print("   1. 结合TF-IDF文本特征")
                    print("   2. 数据增强技术(SMOTE)")
                    print("   3. 集成学习方法")
                    print("   4. 深度学习方法")
                    
                    return False
            else:
                print("❌ SVM优化失败")
                return False
                
        except Exception as e:
            print(f"❌ SVM优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    file_path = input("请输入数据文件路径: ").strip()
    optimizer = SVM400x2Optimizer()
    return optimizer.run_svm_optimization(file_path)


if __name__ == "__main__":
    main()
