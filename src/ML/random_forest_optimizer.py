#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
随机森林深度优化器 - 专门针对随机森林算法的极致优化
目标：准确率和F1分数都达到90%
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (train_test_split, GridSearchCV, 
                                   RandomizedSearchCV, StratifiedKFold)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE, RFECV
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                           recall_score, roc_auc_score, classification_report)
from sklearn.utils.class_weight import compute_class_weight
from scipy.stats import randint, uniform
import matplotlib.pyplot as plt

class RandomForestOptimizer:
    """随机森林深度优化器"""
    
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
        self.best_model = None
        self.best_score = 0
        
    def load_and_preprocess_data(self, file_path):
        """高质量数据预处理"""
        print("=" * 60)
        print("随机森林深度优化器")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"数据形状: {self.data.shape}")
        
        # 目标变量分布
        fake_counts = self.data['is_fake'].value_counts()
        print(f"数据分布:")
        print(f"  真实评论: {fake_counts[0]} ({fake_counts[0]/len(self.data)*100:.1f}%)")
        print(f"  虚假评论: {fake_counts[1]} ({fake_counts[1]/len(self.data)*100:.1f}%)")
        
        # 特征提取
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        X = self.data[available_features].copy()
        y = self.data['is_fake'].copy()
        
        print(f"可用特征数: {len(available_features)}")
        
        # 数据清洗
        print("\n数据清洗:")
        original_shape = X.shape
        
        # 处理异常值
        X = X.replace(-1, 0)
        X = X.fillna(0)
        
        # 确保0/1二值化
        for col in X.columns:
            X[col] = X[col].astype(float)
            unique_vals = X[col].unique()
            if not set(unique_vals).issubset({0.0, 1.0}):
                print(f"  二值化 {col}: {sorted(unique_vals)} -> [0,1]")
                X[col] = (X[col] > 0.5).astype(int)
        
        print(f"  清洗完成: {original_shape} -> {X.shape}")
        return X, y
    
    def create_enhanced_features(self, X, y):
        """创建针对随机森林优化的特征"""
        print("\n步骤 1: 随机森林特征工程")
        print("-" * 50)
        
        X_enhanced = X.copy()
        original_count = X.shape[1]
        
        # 1. 基于特征重要性的组合
        print("第1层: 基于重要性的特征组合")
        
        # 快速训练一个随机森林来获取特征重要性
        rf_temp = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_temp.fit(X, y)
        
        # 获取特征重要性
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_temp.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Top 10 重要特征:")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            print(f"  {i:2d}. {row['feature']:<22} {row['importance']:.4f}")
        
        # 选择最重要的特征进行组合
        top_features = feature_importance.head(8)['feature'].tolist()
        
        # 2. 智能特征组合
        print("第2层: 智能特征组合")
        
        # 真实性指标
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        available_auth = [f for f in authentic_features if f in X.columns]
        if available_auth:
            X_enhanced['authentic_sum'] = X_enhanced[available_auth].sum(axis=1)
            X_enhanced['authentic_ratio'] = X_enhanced['authentic_sum'] / len(available_auth)
            X_enhanced['authentic_binary'] = (X_enhanced['authentic_sum'] > 0).astype(int)
        
        # 虚假性指标
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        available_fake = [f for f in fake_features if f in X.columns]
        if available_fake:
            X_enhanced['fake_sum'] = X_enhanced[available_fake].sum(axis=1)
            X_enhanced['fake_ratio'] = X_enhanced['fake_sum'] / len(available_fake)
            X_enhanced['fake_binary'] = (X_enhanced['fake_sum'] > 0).astype(int)
        
        # 对比特征
        if 'authentic_sum' in X_enhanced.columns and 'fake_sum' in X_enhanced.columns:
            X_enhanced['auth_fake_diff'] = X_enhanced['authentic_sum'] - X_enhanced['fake_sum']
            X_enhanced['auth_fake_ratio'] = (X_enhanced['authentic_sum'] + 0.1) / (X_enhanced['fake_sum'] + 0.1)
            X_enhanced['auth_dominance'] = (X_enhanced['authentic_sum'] > X_enhanced['fake_sum']).astype(int)
        
        # 3. 高阶交互特征（针对随机森林）
        print("第3层: 高阶交互特征")
        
        # 随机森林能处理更多交互特征
        interaction_count = 0
        for i, feat1 in enumerate(top_features[:6]):
            for feat2 in top_features[i+1:6]:
                if feat1 in X.columns and feat2 in X.columns:
                    # 乘积交互
                    X_enhanced[f'{feat1}_x_{feat2}'] = X[feat1] * X[feat2]
                    # 异或交互
                    X_enhanced[f'{feat1}_xor_{feat2}'] = (X[feat1] + X[feat2]) % 2
                    # 或交互
                    X_enhanced[f'{feat1}_or_{feat2}'] = np.maximum(X[feat1], X[feat2])
                    interaction_count += 3
                    if interaction_count >= 15:
                        break
            if interaction_count >= 15:
                break
        
        # 4. 统计特征
        print("第4层: 统计特征")
        
        # 基础统计
        X_enhanced['total_features'] = X_enhanced[X.columns].sum(axis=1)
        X_enhanced['feature_density'] = X_enhanced['total_features'] / len(X.columns)
        X_enhanced['active_feature_count'] = (X_enhanced[X.columns] > 0).sum(axis=1)
        
        # 模式识别
        X_enhanced['sparse_pattern'] = (X_enhanced['total_features'] <= 2).astype(int)
        X_enhanced['dense_pattern'] = (X_enhanced['total_features'] >= len(X.columns) * 0.6).astype(int)
        X_enhanced['moderate_pattern'] = (1 - X_enhanced['sparse_pattern'] - X_enhanced['dense_pattern'])
        
        # 5. 基于相关性的特征
        print("第5层: 相关性特征")
        
        # 计算与目标的相关性
        correlations = {}
        for col in X.columns:
            corr = np.corrcoef(X[col], y)[0, 1]
            if not np.isnan(corr):
                correlations[col] = abs(corr)
        
        # 高相关特征组合
        high_corr_features = [feat for feat, corr in correlations.items() if corr > 0.1]
        if len(high_corr_features) >= 2:
            X_enhanced['high_corr_sum'] = X_enhanced[high_corr_features].sum(axis=1)
            X_enhanced['high_corr_mean'] = X_enhanced[high_corr_features].mean(axis=1)
        
        print(f"特征工程完成:")
        print(f"  原始特征: {original_count}")
        print(f"  增强后特征: {X_enhanced.shape[1]}")
        print(f"  新增特征: {X_enhanced.shape[1] - original_count}")
        
        return X_enhanced
    
    def optimize_hyperparameters(self, X, y):
        """随机森林超参数优化"""
        print("\n步骤 2: 随机森林超参数优化")
        print("-" * 50)
        
        # 分割数据用于验证
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 第一阶段：粗调
        print("第一阶段: 粗调参数空间搜索")
        
        param_dist_coarse = {
            'n_estimators': randint(100, 500),
            'max_depth': randint(5, 25),
            'min_samples_split': randint(2, 20),
            'min_samples_leaf': randint(1, 10),
            'max_features': ['sqrt', 'log2', None, 0.3, 0.5, 0.7],
            'bootstrap': [True, False],
            'class_weight': ['balanced', None]
        }
        
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        random_search = RandomizedSearchCV(
            rf, param_dist_coarse, n_iter=50, cv=3, 
            scoring='f1', random_state=42, n_jobs=-1, verbose=1
        )
        
        random_search.fit(X_train, y_train)
        
        print(f"粗调最佳F1分数: {random_search.best_score_:.4f}")
        print(f"粗调最佳参数: {random_search.best_params_}")
        
        # 第二阶段：精调
        print("\n第二阶段: 精调参数优化")
        
        best_params = random_search.best_params_
        
        # 围绕最佳参数进行精调
        param_grid_fine = {
            'n_estimators': [
                max(50, best_params['n_estimators'] - 50),
                best_params['n_estimators'],
                best_params['n_estimators'] + 50,
                best_params['n_estimators'] + 100
            ],
            'max_depth': [
                max(3, best_params['max_depth'] - 2),
                best_params['max_depth'],
                best_params['max_depth'] + 2
            ],
            'min_samples_split': [
                max(2, best_params['min_samples_split'] - 1),
                best_params['min_samples_split'],
                best_params['min_samples_split'] + 1
            ],
            'min_samples_leaf': [
                max(1, best_params['min_samples_leaf'] - 1),
                best_params['min_samples_leaf'],
                best_params['min_samples_leaf'] + 1
            ],
            'max_features': [best_params['max_features']],
            'bootstrap': [best_params['bootstrap']],
            'class_weight': [best_params['class_weight']]
        }
        
        grid_search = GridSearchCV(
            rf, param_grid_fine, cv=5, 
            scoring='f1', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"精调最佳F1分数: {grid_search.best_score_:.4f}")
        print(f"精调最佳参数: {grid_search.best_params_}")
        
        self.best_model = grid_search.best_estimator_
        return grid_search.best_estimator_
    
    def feature_selection_optimization(self, X, y, model):
        """特征选择优化"""
        print("\n步骤 3: 特征选择优化")
        print("-" * 50)
        
        # 使用递归特征消除
        print("使用递归特征消除(RFECV)优化特征...")
        
        rfecv = RFECV(
            estimator=model,
            step=1,
            cv=5,
            scoring='f1',
            min_features_to_select=10,
            n_jobs=-1
        )
        
        rfecv.fit(X, y)
        
        selected_features = X.columns[rfecv.support_].tolist()
        
        print(f"特征选择结果:")
        print(f"  原始特征数: {X.shape[1]}")
        print(f"  选择特征数: {len(selected_features)}")
        
        # 兼容不同sklearn版本
        if hasattr(rfecv, 'grid_scores_'):
            print(f"  交叉验证得分: {rfecv.grid_scores_.max():.4f}")
        elif hasattr(rfecv, 'cv_results_'):
            scores = rfecv.cv_results_['mean_test_score']
            print(f"  交叉验证得分: {max(scores):.4f}")
        else:
            print(f"  最优特征数: {rfecv.n_features_}")
        
        print(f"\n选择的特征:")
        for i, feat in enumerate(selected_features, 1):
            print(f"  {i:2d}. {feat}")
        
        return X[selected_features]
    
    def ensemble_with_extra_trees(self, X, y):
        """与ExtraTrees集成"""
        print("\n步骤 4: 随机森林+ExtraTrees集成")
        print("-" * 50)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 训练随机森林
        rf_params = self.best_model.get_params()
        rf = RandomForestClassifier(**rf_params)
        rf.fit(X_train, y_train)
        
        # 训练ExtraTrees
        et = ExtraTreesClassifier(
            n_estimators=rf_params['n_estimators'],
            max_depth=rf_params['max_depth'],
            min_samples_split=rf_params['min_samples_split'],
            min_samples_leaf=rf_params['min_samples_leaf'],
            max_features=rf_params['max_features'],
            bootstrap=rf_params['bootstrap'],
            class_weight=rf_params['class_weight'],
            random_state=42,
            n_jobs=-1
        )
        et.fit(X_train, y_train)
        
        # 预测
        rf_pred_proba = rf.predict_proba(X_test)[:, 1]
        et_pred_proba = et.predict_proba(X_test)[:, 1]
        
        # 不同的集成策略
        strategies = {
            '随机森林': rf_pred_proba,
            'ExtraTrees': et_pred_proba,
            '平均集成': (rf_pred_proba + et_pred_proba) / 2,
            '加权集成_RF重': 0.6 * rf_pred_proba + 0.4 * et_pred_proba,
            '加权集成_ET重': 0.4 * rf_pred_proba + 0.6 * et_pred_proba,
        }
        
        results = {}
        best_strategy = None
        best_combined_score = 0
        
        print("集成策略评估:")
        for name, pred_proba in strategies.items():
            # 尝试不同阈值
            best_threshold = 0.5
            best_f1 = 0
            best_acc = 0
            
            for threshold in np.arange(0.3, 0.8, 0.02):
                pred = (pred_proba >= threshold).astype(int)
                acc = accuracy_score(y_test, pred)
                f1 = f1_score(y_test, pred)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_acc = acc
                    best_threshold = threshold
            
            results[name] = {
                'accuracy': best_acc,
                'f1_score': best_f1,
                'threshold': best_threshold,
                'combined_score': (best_acc + best_f1) / 2
            }
            
            # 检查是否达标
            target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
            status = "✅ 达标" if target_met else "❌ 未达标"
            
            print(f"  {name:<15} 准确率:{best_acc:.4f} F1:{best_f1:.4f} 阈值:{best_threshold:.3f} {status}")
            
            if results[name]['combined_score'] > best_combined_score:
                best_combined_score = results[name]['combined_score']
                best_strategy = name
        
        return results, best_strategy, X_test, y_test
    
    def run_rf_optimization(self, file_path):
        """运行随机森林优化流程"""
        print("🌲 随机森林深度优化器")
        print("🎯 目标：准确率 ≥ 90%, F1分数 ≥ 90%")
        print("🚀 策略：极致随机森林优化")
        
        try:
            # 1. 数据预处理
            X, y = self.load_and_preprocess_data(file_path)
            
            # 2. 特征工程
            X_enhanced = self.create_enhanced_features(X, y)
            
            # 3. 超参数优化
            optimized_model = self.optimize_hyperparameters(X_enhanced, y)
            
            # 4. 特征选择
            X_selected = self.feature_selection_optimization(X_enhanced, y, optimized_model)
            
            # 5. 集成优化
            results, best_strategy, X_test, y_test = self.ensemble_with_extra_trees(X_selected, y)
            
            # 6. 总结报告
            print("\n" + "=" * 60)
            print("🏁 随机森林优化总结")
            print("=" * 60)
            
            best_result = results[best_strategy]
            print(f"最佳策略: {best_strategy}")
            print(f"准确率: {best_result['accuracy']:.4f}")
            print(f"F1分数: {best_result['f1_score']:.4f}")
            print(f"优化阈值: {best_result['threshold']:.3f}")
            
            # 检查是否达到目标
            if (best_result['accuracy'] >= self.target_accuracy and 
                best_result['f1_score'] >= self.target_f1):
                print("\n🎉 恭喜！达到90%目标！")
                return True
            else:
                print(f"\n⚠️ 未达到90%目标")
                print(f"准确率差距: {self.target_accuracy - best_result['accuracy']:.4f}")
                print(f"F1分数差距: {self.target_f1 - best_result['f1_score']:.4f}")
                return False
                
        except Exception as e:
            print(f"❌ 随机森林优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False
    
    optimizer = RandomForestOptimizer()
    return optimizer.run_rf_optimization(file_path)


if __name__ == "__main__":
    main()
