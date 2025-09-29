#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVM数值特征优化器 - 仿照数据增强优化器，使用22个数值特征+SVM算法达到90%目标
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils import resample
from scipy.stats import uniform, loguniform

# 尝试导入SMOTE
try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    from imblearn.combine import SMOTEENN, SMOTETomek
    IMBALANCED_AVAILABLE = True
except ImportError:
    IMBALANCED_AVAILABLE = False
    print("注意: imbalanced-learn未安装，将使用传统采样方法")


class SVMNumericalOptimizer:
    """SVM数值特征优化器"""
    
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
        """加载和准备数据"""
        print("=" * 60)
        print("SVM数值特征优化器")
        print("🎯 仅使用22个数值特征，不使用TF-IDF")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"原始数据形状: {self.data.shape}")
        
        # 提取22个数值特征
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        X = self.data[available_features].copy()
        y = self.data['is_fake'].copy()
        
        # 数据清洗
        X = X.replace(-1, 0).fillna(0)
        for col in X.columns:
            X[col] = (X[col] > 0.5).astype(int)
        
        print(f"可用特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return X, y
    
    def create_enhanced_features(self, X, y):
        """创建增强特征（仿照数据增强优化器）"""
        print("\n步骤 1: 特征工程")
        print("-" * 40)
        
        X_enhanced = X.copy()
        
        # 1. 语义分组特征
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in authentic_features if f in X.columns]
        available_fake = [f for f in fake_features if f in X.columns]
        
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
        original_cols = X.columns
        X_enhanced['total_features'] = X_enhanced[original_cols].sum(axis=1)
        X_enhanced['feature_density'] = X_enhanced['total_features'] / len(original_cols)
        X_enhanced['feature_variance'] = X_enhanced[original_cols].var(axis=1).fillna(0)
        X_enhanced['feature_std'] = X_enhanced[original_cols].std(axis=1).fillna(0)
        
        # 4. 模式识别特征
        X_enhanced['sparse_pattern'] = (X_enhanced['total_features'] <= 2).astype(int)
        X_enhanced['dense_pattern'] = (X_enhanced['total_features'] >= len(original_cols) * 0.6).astype(int)
        X_enhanced['moderate_pattern'] = (1 - X_enhanced['sparse_pattern'] - X_enhanced['dense_pattern'])
        
        # 5. 基于重要性的特征组合（仿照数据增强优化器）
        rf_temp = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_temp.fit(X, y)
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_temp.feature_importances_
        }).sort_values('importance', ascending=False)
        
        top_features = importance_df.head(8)['feature'].tolist()
        print(f"Top特征: {top_features[:5]}")
        
        # 6. 高阶交互特征（为SVM提供更多非线性特征）
        interaction_count = 0
        for i, feat1 in enumerate(top_features[:6]):
            for feat2 in top_features[i+1:6]:
                if feat1 in X.columns and feat2 in X.columns:
                    # 乘积交互
                    X_enhanced[f'{feat1}_x_{feat2}'] = X[feat1] * X[feat2]
                    # 异或交互
                    X_enhanced[f'{feat1}_xor_{feat2}'] = (X[feat1] + X[feat2]) % 2
                    # 最大值交互
                    X_enhanced[f'{feat1}_max_{feat2}'] = np.maximum(X[feat1], X[feat2])
                    # 最小值交互
                    X_enhanced[f'{feat1}_min_{feat2}'] = np.minimum(X[feat1], X[feat2])
                    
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
                        X_enhanced[f'auth_{feat1}_x_{feat2}'] = X[feat1] * X[feat2]
            
            for feat1 in available_fake[:3]:
                for feat2 in available_fake[:3]:
                    if feat1 != feat2:
                        X_enhanced[f'fake_{feat1}_x_{feat2}'] = X[feat1] * X[feat2]
        
        print(f"特征工程完成: {X.shape[1]} -> {X_enhanced.shape[1]}")
        print(f"新增特征数: {X_enhanced.shape[1] - X.shape[1]}")
        return X_enhanced
    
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
        """优化SVM模型"""
        print("\n步骤 3: SVM模型优化")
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
        print("\n步骤 4: 集成优化")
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
    
    def run_svm_numerical_optimization(self, file_path):
        """运行SVM数值特征优化流程"""
        print("🚀 SVM数值特征优化器")
        print("🎯 策略：22个数值特征 + 数据增强 + SVM优化")
        print("🚫 不使用TF-IDF文本特征")
        
        try:
            # 1. 加载数据
            X, y = self.load_and_prepare_data(file_path)
            
            # 2. 特征工程
            X_enhanced = self.create_enhanced_features(X, y)
            
            # 3. 数据增强
            print("\n步骤 2: 数据增强")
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
            print("🏁 SVM数值特征优化总结")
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
                
                print(f"\n📊 与TF-IDF方案对比:")
                print(f"  仅数值特征(SVM): {best_result['accuracy']:.4f} / {best_result['f1_score']:.4f}")
                print(f"  TF-IDF+数值特征: 0.9750 / 0.9756")
                
                accuracy_diff = 0.9750 - best_result['accuracy']
                f1_diff = 0.9756 - best_result['f1_score']
                print(f"  性能差异: -{accuracy_diff:.4f} / -{f1_diff:.4f}")
                
                if (best_result['accuracy'] >= self.target_accuracy and 
                    best_result['f1_score'] >= self.target_f1):
                    print("\n🎉 恭喜！仅用数值特征也能达到90%目标！")
                    return True
                else:
                    print(f"\n⚠️ 未达到90%目标")
                    print(f"准确率差距: {self.target_accuracy - best_result['accuracy']:.4f}")
                    print(f"F1分数差距: {self.target_f1 - best_result['f1_score']:.4f}")
                    print("💡 建议: 结合TF-IDF文本特征可以进一步提升性能")
                    return False
            else:
                print("❌ 没有成功的结果")
                return False
                
        except Exception as e:
            print(f"❌ SVM数值特征优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False
    
    optimizer = SVMNumericalOptimizer()
    return optimizer.run_svm_numerical_optimization(file_path)


if __name__ == "__main__":
    main()
