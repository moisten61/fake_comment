#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVM优化器 - 专门使用SVM算法进行虚假评论检测
SVM在高维稀疏数据(TF-IDF)上通常表现优秀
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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from sklearn.feature_selection import SelectKBest, f_classif
from scipy.stats import uniform, loguniform

class SVMOptimizer:
    """SVM优化器"""
    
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
        self.best_scaler = None
        self.best_vectorizer = None
        
    def load_and_prepare_data(self, file_path):
        """加载和准备数据"""
        print("=" * 60)
        print("SVM优化器 - 专门针对SVM算法优化")
        print("=" * 60)
        
        data = pd.read_csv(file_path)
        print(f"数据形状: {data.shape}")
        
        # 检查comment_text列
        if 'comment_text' not in data.columns:
            print("❌ 没有comment_text列，只使用数值特征")
            texts = None
        else:
            texts = data['comment_text'].fillna('').astype(str)
            print(f"✅ 找到文本特征，样本数: {len(texts)}")
        
        y = data['is_fake'].copy()
        
        # 数值特征
        available_features = [col for col in self.feature_columns if col in data.columns]
        X_numerical = data[available_features].copy()
        X_numerical = X_numerical.replace(-1, 0).fillna(0)
        for col in X_numerical.columns:
            X_numerical[col] = (X_numerical[col] > 0.5).astype(int)
        
        print(f"数值特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return texts, X_numerical, y
    
    def create_tfidf_features(self, texts):
        """创建TF-IDF特征"""
        print("\n步骤 1: TF-IDF特征工程")
        print("-" * 50)
        
        if texts is None:
            print("没有文本数据，跳过TF-IDF特征")
            return None, None
        
        # SVM优化的TF-IDF参数
        print("为SVM优化TF-IDF参数...")
        
        # SVM对特征缩放敏感，但在TF-IDF上通常表现很好
        vectorizer = TfidfVectorizer(
            max_features=2000,      # SVM可以处理更多特征
            ngram_range=(1, 2),     # 1-gram和2-gram
            min_df=2,               # 最少出现2次
            max_df=0.95,            # 最多95%文档包含
            stop_words='english',   # 英文停用词
            sublinear_tf=True,      # 对TF取对数
            smooth_idf=True,        # 平滑IDF
            norm='l2',              # L2归一化，适合SVM
            use_idf=True
        )
        
        # 训练TF-IDF
        X_tfidf = vectorizer.fit_transform(texts)
        print(f"TF-IDF特征维度: {X_tfidf.shape[1]}")
        
        # 转换为DataFrame
        X_tfidf_df = pd.DataFrame(
            X_tfidf.toarray(),
            columns=[f'tfidf_{i}' for i in range(X_tfidf.shape[1])]
        )
        
        # 添加TF-IDF统计特征
        X_tfidf_df['tfidf_sum'] = X_tfidf_df.sum(axis=1)
        X_tfidf_df['tfidf_mean'] = X_tfidf_df.mean(axis=1)
        X_tfidf_df['tfidf_std'] = X_tfidf_df.std(axis=1).fillna(0)
        X_tfidf_df['tfidf_max'] = X_tfidf_df.max(axis=1)
        X_tfidf_df['tfidf_nonzero'] = (X_tfidf_df > 0).sum(axis=1)
        
        print(f"增强后TF-IDF特征数: {X_tfidf_df.shape[1]}")
        
        return X_tfidf_df, vectorizer
    
    def enhance_numerical_features(self, X_numerical):
        """增强数值特征"""
        print("\n步骤 2: 数值特征增强")
        print("-" * 50)
        
        X_enhanced = X_numerical.copy()
        
        # 语义分组特征
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in authentic_features if f in X_numerical.columns]
        available_fake = [f for f in fake_features if f in X_numerical.columns]
        
        if available_auth:
            X_enhanced['auth_sum'] = X_enhanced[available_auth].sum(axis=1)
            X_enhanced['auth_mean'] = X_enhanced[available_auth].mean(axis=1)
            X_enhanced['auth_max'] = X_enhanced[available_auth].max(axis=1)
            
        if available_fake:
            X_enhanced['fake_sum'] = X_enhanced[available_fake].sum(axis=1)
            X_enhanced['fake_mean'] = X_enhanced[available_fake].mean(axis=1)
            X_enhanced['fake_max'] = X_enhanced[available_fake].max(axis=1)
        
        # 对比特征
        if 'auth_sum' in X_enhanced.columns and 'fake_sum' in X_enhanced.columns:
            X_enhanced['auth_fake_diff'] = X_enhanced['auth_sum'] - X_enhanced['fake_sum']
            X_enhanced['auth_fake_ratio'] = (X_enhanced['auth_sum'] + 0.1) / (X_enhanced['fake_sum'] + 0.1)
            X_enhanced['auth_dominance'] = (X_enhanced['auth_sum'] > X_enhanced['fake_sum']).astype(int)
        
        # 统计特征
        original_cols = X_numerical.columns
        X_enhanced['total_features'] = X_enhanced[original_cols].sum(axis=1)
        X_enhanced['feature_density'] = X_enhanced['total_features'] / len(original_cols)
        X_enhanced['feature_variance'] = X_enhanced[original_cols].var(axis=1).fillna(0)
        
        # 交互特征（SVM可以通过核函数处理，但我们也可以显式添加一些）
        if len(original_cols) >= 3:
            # 选择最重要的特征进行交互
            important_features = original_cols[:6]  # 前6个特征
            for i, feat1 in enumerate(important_features):
                for feat2 in important_features[i+1:i+3]:  # 限制交互特征数量
                    X_enhanced[f'{feat1}_x_{feat2}'] = X_enhanced[feat1] * X_enhanced[feat2]
        
        print(f"数值特征增强: {X_numerical.shape[1]} -> {X_enhanced.shape[1]}")
        return X_enhanced
    
    def combine_features(self, X_tfidf, X_numerical):
        """合并所有特征"""
        print("\n步骤 3: 特征合并")
        print("-" * 50)
        
        if X_tfidf is not None:
            # 确保索引对齐
            X_tfidf.index = X_numerical.index
            X_combined = pd.concat([X_numerical, X_tfidf], axis=1)
            print(f"合并特征: 数值({X_numerical.shape[1]}) + TF-IDF({X_tfidf.shape[1]}) = {X_combined.shape[1]}")
        else:
            X_combined = X_numerical
            print(f"仅使用数值特征: {X_combined.shape[1]}")
        
        return X_combined
    
    def optimize_svm_hyperparameters(self, X, y):
        """SVM超参数优化"""
        print("\n步骤 4: SVM超参数优化")
        print("-" * 50)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 特征缩放（SVM对缩放敏感）
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"训练集: {X_train_scaled.shape}, 测试集: {X_test_scaled.shape}")
        
        # 第一阶段：粗调（Random Search）
        print("\n第一阶段: 随机搜索粗调")
        
        # SVM参数分布
        param_distributions = {
            'C': loguniform(0.01, 100),      # 正则化参数
            'kernel': ['linear', 'rbf', 'poly'],  # 核函数
            'gamma': ['scale', 'auto'] + list(loguniform(1e-4, 1e-1).rvs(5)),  # RBF核参数
            'degree': [2, 3, 4],             # 多项式核的度数
            'class_weight': ['balanced', None]  # 类别权重
        }
        
        # 随机搜索
        svm = SVC(random_state=42, probability=True)  # probability=True for predict_proba
        
        random_search = RandomizedSearchCV(
            svm, param_distributions, 
            n_iter=50,              # 50次随机尝试
            cv=3,                   # 3折交叉验证
            scoring='f1',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        random_search.fit(X_train_scaled, y_train)
        
        print(f"粗调最佳F1分数: {random_search.best_score_:.4f}")
        print(f"粗调最佳参数: {random_search.best_params_}")
        
        # 第二阶段：精调（Grid Search）
        print("\n第二阶段: 网格搜索精调")
        
        best_params = random_search.best_params_
        
        # 围绕最佳参数进行精调
        if best_params['kernel'] == 'rbf':
            param_grid = {
                'C': [best_params['C'] * 0.1, best_params['C'], best_params['C'] * 10],
                'kernel': ['rbf'],
                'gamma': [best_params['gamma']],
                'class_weight': [best_params['class_weight']]
            }
        elif best_params['kernel'] == 'linear':
            param_grid = {
                'C': [best_params['C'] * 0.1, best_params['C'], best_params['C'] * 10],
                'kernel': ['linear'],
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
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        print(f"精调最佳F1分数: {grid_search.best_score_:.4f}")
        print(f"精调最佳参数: {grid_search.best_params_}")
        
        # 保存最佳模型和预处理器
        self.best_model = grid_search.best_estimator_
        self.best_scaler = scaler
        
        return grid_search.best_estimator_, scaler, X_test_scaled, y_test
    
    def evaluate_svm_model(self, model, scaler, X_test, y_test):
        """评估SVM模型"""
        print("\n步骤 5: SVM模型评估")
        print("-" * 50)
        
        # 预测
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # 阈值优化
        print("优化决策阈值...")
        
        best_threshold = 0.5
        best_combined_score = 0
        best_metrics = {}
        
        thresholds = np.arange(0.1, 0.9, 0.02)
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            
            combined_score = (acc + f1) / 2
            
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                best_threshold = threshold
                best_metrics = {
                    'accuracy': acc,
                    'f1_score': f1,
                    'precision': precision,
                    'recall': recall,
                    'threshold': threshold
                }
        
        print(f"\n最优阈值: {best_threshold:.3f}")
        print(f"最佳性能指标:")
        print(f"  准确率: {best_metrics['accuracy']:.4f}")
        print(f"  F1分数: {best_metrics['f1_score']:.4f}")
        print(f"  精确率: {best_metrics['precision']:.4f}")
        print(f"  召回率: {best_metrics['recall']:.4f}")
        
        # 检查是否达标
        target_met = (best_metrics['accuracy'] >= self.target_accuracy and 
                     best_metrics['f1_score'] >= self.target_f1)
        status = "✅ 达标" if target_met else "❌ 未达标"
        print(f"  状态: {status}")
        
        # 详细分类报告
        y_pred_final = (y_pred_proba >= best_threshold).astype(int)
        print(f"\n详细分类报告:")
        print(classification_report(y_test, y_pred_final, target_names=['真实', '虚假']))
        
        return best_metrics, target_met
    
    def compare_svm_kernels(self, X, y):
        """比较不同SVM核函数的效果"""
        print("\n步骤 6: SVM核函数对比")
        print("-" * 50)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        kernels_config = {
            'Linear SVM': {'kernel': 'linear', 'C': 1.0},
            'RBF SVM': {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale'},
            'Poly SVM': {'kernel': 'poly', 'C': 1.0, 'degree': 3, 'gamma': 'scale'},
            'Sigmoid SVM': {'kernel': 'sigmoid', 'C': 1.0, 'gamma': 'scale'}
        }
        
        kernel_results = {}
        
        for name, params in kernels_config.items():
            print(f"\n测试 {name}...")
            
            try:
                svm = SVC(probability=True, random_state=42, **params)
                svm.fit(X_train_scaled, y_train)
                
                y_pred_proba = svm.predict_proba(X_test_scaled)[:, 1]
                
                # 简单阈值优化
                best_acc, best_f1, best_threshold = 0, 0, 0.5
                for threshold in np.arange(0.3, 0.8, 0.05):
                    y_pred = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred)
                    
                    if (acc + f1) / 2 > (best_acc + best_f1) / 2:
                        best_acc, best_f1, best_threshold = acc, f1, threshold
                
                kernel_results[name] = {
                    'accuracy': best_acc,
                    'f1_score': best_f1,
                    'threshold': best_threshold,
                    'params': params
                }
                
                print(f"  准确率: {best_acc:.4f}")
                print(f"  F1分数: {best_f1:.4f}")
                print(f"  阈值: {best_threshold:.3f}")
                
            except Exception as e:
                print(f"  {name} 失败: {e}")
        
        # 找出最佳核函数
        if kernel_results:
            best_kernel = max(kernel_results.items(), 
                            key=lambda x: (x[1]['accuracy'] + x[1]['f1_score']) / 2)
            print(f"\n🏆 最佳核函数: {best_kernel[0]}")
            print(f"   性能: 准确率={best_kernel[1]['accuracy']:.4f}, F1={best_kernel[1]['f1_score']:.4f}")
        
        return kernel_results
    
    def run_svm_optimization(self, file_path):
        """运行SVM优化流程"""
        print("🚀 SVM优化器")
        print("🎯 目标: 准确率 ≥ 90%, F1分数 ≥ 90%")
        print("🔧 策略: SVM + TF-IDF + 数值特征")
        
        try:
            # 1. 加载数据
            texts, X_numerical, y = self.load_and_prepare_data(file_path)
            
            # 2. 创建TF-IDF特征
            X_tfidf, vectorizer = self.create_tfidf_features(texts)
            self.best_vectorizer = vectorizer
            
            # 3. 增强数值特征
            X_numerical_enhanced = self.enhance_numerical_features(X_numerical)
            
            # 4. 合并特征
            X_combined = self.combine_features(X_tfidf, X_numerical_enhanced)
            
            # 5. 核函数对比
            kernel_results = self.compare_svm_kernels(X_combined, y)
            
            # 6. 超参数优化
            best_model, scaler, X_test, y_test = self.optimize_svm_hyperparameters(X_combined, y)
            
            # 7. 模型评估
            final_metrics, target_met = self.evaluate_svm_model(best_model, scaler, X_test, y_test)
            
            # 8. 总结报告
            print("\n" + "=" * 60)
            print("🏁 SVM优化总结")
            print("=" * 60)
            
            print(f"最佳SVM配置:")
            print(f"  核函数: {best_model.kernel}")
            print(f"  C参数: {best_model.C}")
            if hasattr(best_model, 'gamma'):
                print(f"  Gamma: {best_model.gamma}")
            if hasattr(best_model, 'degree'):
                print(f"  多项式度数: {best_model.degree}")
            
            print(f"\n最终性能:")
            print(f"  准确率: {final_metrics['accuracy']:.4f}")
            print(f"  F1分数: {final_metrics['f1_score']:.4f}")
            print(f"  精确率: {final_metrics['precision']:.4f}")
            print(f"  召回率: {final_metrics['recall']:.4f}")
            print(f"  最优阈值: {final_metrics['threshold']:.3f}")
            
            if target_met:
                print("\n🎉 恭喜！SVM达到90%目标！")
                return True
            else:
                print(f"\n⚠️ SVM未达到90%目标")
                print(f"准确率差距: {self.target_accuracy - final_metrics['accuracy']:.4f}")
                print(f"F1分数差距: {self.target_f1 - final_metrics['f1_score']:.4f}")
                return False
                
        except Exception as e:
            print(f"❌ SVM优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False
    
    optimizer = SVMOptimizer()
    return optimizer.run_svm_optimization(file_path)


if __name__ == "__main__":
    main()

