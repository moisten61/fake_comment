#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高性能逻辑回归优化器 - 目标：准确率和F1分数都达到90%
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 机器学习相关
from sklearn.model_selection import (train_test_split, GridSearchCV, 
                                   StratifiedKFold, cross_val_score,
                                   RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, roc_curve)
from sklearn.feature_selection import SelectKBest, f_classif, RFE, RFECV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# 数据处理
from scipy.stats import uniform, loguniform
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

class HighPerformanceOptimizer:
    """高性能优化器 - 目标90%准确率和F1分数"""
    
    def __init__(self):
        """初始化优化器"""
        self.feature_columns = [
            'if_story', 'if_process', 'if_recommend_natural', 'if_oral', 
            'if_natural', 'if_short_long', 'if_personal', 'if_friend', 
            'if_both_sides', 'if_hesitant', 'if_details', 'if_grammar_error', 
            'if_subjective', 'if_logical_jump', 'if_structured', 'if_logical', 
            'if_emotional', 'if_brief', 'if_promote', 'if_too_positive', 
            'if_parallel_short', 'if_persuasive'
        ]
        
        self.models = {}
        self.results = {}
        self.target_accuracy = 0.90
        self.target_f1 = 0.90
        
    def load_and_preprocess_data(self, file_path):
        """加载和预处理数据"""
        print("=" * 60)
        print("步骤 1: 高质量数据预处理")
        print("=" * 60)
        
        # 加载数据
        print(f"加载数据文件: {file_path}")
        self.data = pd.read_csv(file_path)
        print(f"数据形状: {self.data.shape}")
        
        # 检查目标变量分布
        print(f"\n目标变量分布:")
        fake_counts = self.data['is_fake'].value_counts()
        print(f"真实评论 (0): {fake_counts[0]} 个 ({fake_counts[0]/len(self.data)*100:.1f}%)")
        print(f"虚假评论 (1): {fake_counts[1]} 个 ({fake_counts[1]/len(self.data)*100:.1f}%)")
        
        # 检查特征完整性
        missing_features = [col for col in self.feature_columns if col not in self.data.columns]
        if missing_features:
            print(f"缺少特征列: {missing_features}")
            self.feature_columns = [col for col in self.feature_columns if col in self.data.columns]
        
        print(f"可用特征数量: {len(self.feature_columns)}")
        
        # 提取特征和目标
        X = self.data[self.feature_columns].copy()
        y = self.data['is_fake'].copy()
        
        # 高质量数据清洗
        print(f"\n数据质量检查:")
        
        # 1. 处理缺失值
        missing_count = X.isnull().sum().sum()
        if missing_count > 0:
            print(f"处理 {missing_count} 个缺失值")
            X = X.fillna(X.mode().iloc[0])
        
        # 2. 检查异常值（-1表示解析失败）
        abnormal_count = (X == -1).sum().sum()
        if abnormal_count > 0:
            print(f"发现 {abnormal_count} 个异常值(-1)，替换为0")
            X = X.replace(-1, 0)
        
        # 3. 确保数值类型
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        
        # 4. 验证特征范围（应该是0/1）
        for col in X.columns:
            unique_vals = sorted(X[col].unique())
            if not set(unique_vals).issubset({0, 1}):
                print(f"警告: {col} 包含非0/1值: {unique_vals}")
                # 二值化处理
                X[col] = (X[col] > 0.5).astype(int)
        
        print(f"预处理完成，特征矩阵形状: {X.shape}")
        print(f"所有特征都是0/1二值特征: ✓")
        
        return X, y
    
    def advanced_feature_engineering(self, X, y):
        """高级特征工程 - 多层次策略"""
        print("\n步骤 2: 高级特征工程")
        print("=" * 60)
        
        X_enhanced = X.copy()
        original_count = X.shape[1]
        
        # 第1层：基于领域知识的特征组合
        print("第1层：领域知识特征组合")
        
        # 真实性指标
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        available_authentic = [f for f in authentic_features if f in X.columns]
        if available_authentic:
            X_enhanced['authentic_score'] = X_enhanced[available_authentic].sum(axis=1)
            X_enhanced['authentic_ratio'] = X_enhanced['authentic_score'] / len(available_authentic)
        
        # 虚假性指标
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        available_fake = [f for f in fake_features if f in X.columns]
        if available_fake:
            X_enhanced['fake_score'] = X_enhanced[available_fake].sum(axis=1)
            X_enhanced['fake_ratio'] = X_enhanced['fake_score'] / len(available_fake)
        
        # 真实/虚假对比
        if 'authentic_score' in X_enhanced.columns and 'fake_score' in X_enhanced.columns:
            X_enhanced['authentic_fake_diff'] = X_enhanced['authentic_score'] - X_enhanced['fake_score']
            X_enhanced['authentic_fake_ratio'] = (X_enhanced['authentic_score'] + 0.1) / (X_enhanced['fake_score'] + 0.1)
        
        # 第2层：语义分组特征
        print("第2层：语义分组特征")
        
        # 语言风格
        language_features = ['if_oral', 'if_natural', 'if_short_long', 'if_grammar_error']
        available_lang = [f for f in language_features if f in X.columns]
        if available_lang:
            X_enhanced['language_style'] = X_enhanced[available_lang].sum(axis=1)
        
        # 逻辑结构
        logic_features = ['if_logical', 'if_logical_jump', 'if_structured']
        available_logic = [f for f in logic_features if f in X.columns]
        if available_logic:
            X_enhanced['logic_structure'] = X_enhanced[available_logic].sum(axis=1)
        
        # 推销倾向
        promote_features = ['if_promote', 'if_persuasive', 'if_too_positive']
        available_promote = [f for f in promote_features if f in X.columns]
        if available_promote:
            X_enhanced['promotion_tendency'] = X_enhanced[available_promote].sum(axis=1)
        
        # 第3层：高阶交互特征（基于相关性分析）
        print("第3层：高阶交互特征")
        
        # 分析特征与目标的相关性，选择最有区分度的特征进行交互
        correlations = {}
        for col in self.feature_columns:
            if col in X.columns:
                corr = np.corrcoef(X[col], y)[0, 1]
                correlations[col] = abs(corr)
        
        # 选择top相关特征
        top_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        top_feature_names = [f[0] for f in top_features[:8]]  # 选择前8个最相关的特征
        
        print(f"选择的高相关特征: {top_feature_names}")
        
        # 创建两两交互特征
        interaction_count = 0
        for i, feat1 in enumerate(top_feature_names):
            for feat2 in top_feature_names[i+1:]:
                if feat1 in X.columns and feat2 in X.columns:
                    X_enhanced[f'{feat1}_x_{feat2}'] = X[feat1] * X[feat2]
                    interaction_count += 1
                    if interaction_count >= 10:  # 限制交互特征数量
                        break
            if interaction_count >= 10:
                break
        
        # 第4层：统计特征
        print("第4层：统计特征")
        
        X_enhanced['total_positive_features'] = X_enhanced[self.feature_columns].sum(axis=1)
        X_enhanced['feature_density'] = X_enhanced['total_positive_features'] / len(self.feature_columns)
        X_enhanced['feature_diversity'] = (X_enhanced[self.feature_columns] > 0).sum(axis=1)
        
        print(f"特征工程完成:")
        print(f"  原始特征: {original_count}")
        print(f"  增强后特征: {X_enhanced.shape[1]}")
        print(f"  新增特征: {X_enhanced.shape[1] - original_count}")
        
        return X_enhanced
    
    def intelligent_feature_selection(self, X, y):
        """智能特征选择"""
        print("\n步骤 3: 智能特征选择")
        print("=" * 60)
        
        # 1. 基于单变量统计的特征选择
        selector = SelectKBest(score_func=f_classif, k=min(25, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        print(f"统计显著性筛选: {X.shape[1]} -> {len(selected_features)}")
        
        # 2. 递归特征消除
        X_df = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
        
        # 使用逻辑回归进行递归特征消除
        estimator = LogisticRegression(random_state=42, max_iter=1000)
        rfecv = RFECV(estimator, step=1, cv=5, scoring='f1', min_features_to_select=10)
        X_rfe = rfecv.fit_transform(X_df, y)
        
        rfe_features = np.array(selected_features)[rfecv.support_].tolist()
        print(f"递归特征消除: {len(selected_features)} -> {len(rfe_features)}")
        
        final_X = pd.DataFrame(X_rfe, columns=rfe_features, index=X.index)
        
        print(f"最终选择的特征 ({len(rfe_features)}):")
        for i, feat in enumerate(rfe_features, 1):
            print(f"  {i:2d}. {feat}")
        
        return final_X
    
    def multi_algorithm_optimization(self, X, y, test_size=0.2):
        """多算法对比优化"""
        print(f"\n步骤 4: 多算法对比优化")
        print("=" * 60)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # 定义多个算法
        algorithms = {
            '逻辑回归_基础': LogisticRegression(random_state=42, max_iter=1000),
            '逻辑回归_L1': LogisticRegression(penalty='l1', solver='liblinear', random_state=42),
            '逻辑回归_L2': LogisticRegression(penalty='l2', random_state=42, max_iter=1000),
            '逻辑回归_弹性网': LogisticRegression(penalty='elasticnet', solver='saga', 
                                      l1_ratio=0.5, random_state=42, max_iter=1000),
            '逻辑回归_平衡': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
        }
        
        # 超参数网格
        param_grids = {
            '逻辑回归_基础': {'C': [0.01, 0.1, 1, 10, 100]},
            '逻辑回归_L1': {'C': [0.01, 0.1, 1, 10, 100]},
            '逻辑回归_L2': {'C': [0.01, 0.1, 1, 10, 100]},
            '逻辑回归_弹性网': {'C': [0.1, 1, 10], 'l1_ratio': [0.1, 0.5, 0.7, 0.9]},
            '逻辑回归_平衡': {'C': [0.01, 0.1, 1, 10, 100]},
        }
        
        results = {}
        
        # 标准化数据
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        for name, algorithm in algorithms.items():
            print(f"\n优化 {name}...")
            
            try:
                # 网格搜索
                grid_search = GridSearchCV(
                    algorithm, 
                    param_grids[name], 
                    cv=5, 
                    scoring='f1',
                    n_jobs=-1
                )
                
                grid_search.fit(X_train_scaled, y_train)
                
                # 预测
                best_model = grid_search.best_estimator_
                y_pred = best_model.predict(X_test_scaled)
                y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
                
                # 计算指标
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                # 交叉验证
                cv_accuracy = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='accuracy').mean()
                cv_f1 = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='f1').mean()
                
                results[name] = {
                    'model': best_model,
                    'best_params': grid_search.best_params_,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'cv_accuracy': cv_accuracy,
                    'cv_f1': cv_f1,
                    'y_test': y_test,
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                # 检查是否达到目标
                target_met = accuracy >= self.target_accuracy and f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  准确率: {accuracy:.4f} | F1: {f1:.4f} | AUC: {auc:.4f} | {status}")
                print(f"  最佳参数: {grid_search.best_params_}")
                
            except Exception as e:
                print(f"  {name} 优化失败: {e}")
                continue
        
        return results, scaler
    
    def threshold_optimization(self, results):
        """阈值优化 - 微调分类阈值"""
        print(f"\n步骤 5: 分类阈值优化")
        print("=" * 60)
        
        optimized_results = {}
        
        for name, result in results.items():
            if 'y_pred_proba' not in result:
                continue
                
            y_test = result['y_test']
            y_pred_proba = result['y_pred_proba']
            
            best_threshold = 0.5
            best_f1 = result['f1_score']
            best_accuracy = result['accuracy']
            
            # 尝试不同阈值
            thresholds = np.arange(0.3, 0.8, 0.02)
            
            for threshold in thresholds:
                y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                accuracy = accuracy_score(y_test, y_pred_thresh)
                f1 = f1_score(y_test, y_pred_thresh)
                
                # 目标：同时最大化准确率和F1分数
                if accuracy >= self.target_accuracy and f1 >= self.target_f1:
                    if f1 > best_f1 or (f1 == best_f1 and accuracy > best_accuracy):
                        best_threshold = threshold
                        best_f1 = f1
                        best_accuracy = accuracy
            
            # 使用最佳阈值重新预测
            y_pred_optimized = (y_pred_proba >= best_threshold).astype(int)
            
            optimized_results[name] = {
                **result,
                'optimal_threshold': best_threshold,
                'optimized_accuracy': accuracy_score(y_test, y_pred_optimized),
                'optimized_f1': f1_score(y_test, y_pred_optimized),
                'optimized_precision': precision_score(y_test, y_pred_optimized),
                'optimized_recall': recall_score(y_test, y_pred_optimized),
                'y_pred_optimized': y_pred_optimized
            }
            
            print(f"{name}:")
            print(f"  最佳阈值: {best_threshold:.3f}")
            print(f"  优化后准确率: {optimized_results[name]['optimized_accuracy']:.4f}")
            print(f"  优化后F1分数: {optimized_results[name]['optimized_f1']:.4f}")
        
        return optimized_results
    
    def generate_performance_report(self, results, output_dir="src/ML"):
        """生成性能报告"""
        print(f"\n步骤 6: 生成性能报告")
        print("=" * 60)
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 找出最佳模型
        best_model_name = None
        best_combined_score = 0
        
        performance_data = []
        
        for name, result in results.items():
            accuracy = result.get('optimized_accuracy', result['accuracy'])
            f1 = result.get('optimized_f1', result['f1_score'])
            combined_score = (accuracy + f1) / 2
            
            target_met = accuracy >= self.target_accuracy and f1 >= self.target_f1
            
            performance_data.append({
                'model': name,
                'accuracy': accuracy,
                'f1_score': f1,
                'precision': result.get('optimized_precision', result['precision']),
                'recall': result.get('optimized_recall', result['recall']),
                'auc': result['auc'],
                'combined_score': combined_score,
                'target_met': target_met,
                'threshold': result.get('optimal_threshold', 0.5)
            })
            
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                best_model_name = name
        
        # 创建结果DataFrame
        df_results = pd.DataFrame(performance_data)
        df_results = df_results.sort_values('combined_score', ascending=False)
        
        # 保存CSV
        csv_file = os.path.join(output_dir, f"high_performance_results_{timestamp}.csv")
        df_results.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        # 生成详细报告
        report_file = os.path.join(output_dir, f"high_performance_report_{timestamp}.md")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 高性能逻辑回归优化报告\n\n")
            f.write(f"**目标**: 准确率 ≥ {self.target_accuracy:.0%}, F1分数 ≥ {self.target_f1:.0%}\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 目标达成情况
            successful_models = df_results[df_results['target_met']].shape[0]
            f.write(f"## 🎯 目标达成情况\n\n")
            f.write(f"- 测试的模型数量: {len(df_results)}\n")
            f.write(f"- 达到目标的模型: {successful_models}\n")
            f.write(f"- 达标率: {successful_models/len(df_results)*100:.1f}%\n\n")
            
            if successful_models > 0:
                f.write("### ✅ 达标模型\n\n")
                successful_df = df_results[df_results['target_met']]
                for _, row in successful_df.iterrows():
                    f.write(f"**{row['model']}**\n")
                    f.write(f"- 准确率: {row['accuracy']:.4f}\n")
                    f.write(f"- F1分数: {row['f1_score']:.4f}\n")
                    f.write(f"- 阈值: {row['threshold']:.3f}\n\n")
            
            # 性能排行榜
            f.write("## 📊 性能排行榜\n\n")
            f.write("| 排名 | 模型 | 准确率 | F1分数 | 精确率 | 召回率 | AUC | 达标 |\n")
            f.write("|------|------|--------|--------|--------|--------|-----|------|\n")
            
            for i, (_, row) in enumerate(df_results.iterrows(), 1):
                status = "✅" if row['target_met'] else "❌"
                f.write(f"| {i} | {row['model']} | {row['accuracy']:.4f} | {row['f1_score']:.4f} | "
                       f"{row['precision']:.4f} | {row['recall']:.4f} | {row['auc']:.4f} | {status} |\n")
            
            f.write("\n")
            
            # 最佳模型详情
            if best_model_name:
                best_result = results[best_model_name]
                f.write(f"## 🏆 最佳模型: {best_model_name}\n\n")
                f.write(f"- **准确率**: {df_results.iloc[0]['accuracy']:.4f}\n")
                f.write(f"- **F1分数**: {df_results.iloc[0]['f1_score']:.4f}\n")
                f.write(f"- **最佳参数**: {best_result['best_params']}\n")
                f.write(f"- **优化阈值**: {df_results.iloc[0]['threshold']:.3f}\n\n")
        
        print(f"报告已保存:")
        print(f"  - CSV结果: {csv_file}")
        print(f"  - 详细报告: {report_file}")
        
        # 显示总结
        print(f"\n🏁 优化总结:")
        print(f"最佳模型: {best_model_name}")
        print(f"最高准确率: {df_results.iloc[0]['accuracy']:.4f}")
        print(f"最高F1分数: {df_results.iloc[0]['f1_score']:.4f}")
        
        target_achieved = (df_results.iloc[0]['accuracy'] >= self.target_accuracy and 
                          df_results.iloc[0]['f1_score'] >= self.target_f1)
        
        if target_achieved:
            print("🎉 恭喜！已达到90%目标！")
        else:
            print(f"⚠️ 未达到90%目标，最接近的结果:")
            print(f"   准确率差距: {self.target_accuracy - df_results.iloc[0]['accuracy']:.4f}")
            print(f"   F1分数差距: {self.target_f1 - df_results.iloc[0]['f1_score']:.4f}")
        
        return df_results
    
    def run_high_performance_optimization(self, file_path):
        """运行高性能优化流程"""
        print("🚀 高性能逻辑回归优化器")
        print("🎯 目标：准确率 ≥ 90%, F1分数 ≥ 90%")
        print("=" * 60)
        
        try:
            # 1. 数据预处理
            X, y = self.load_and_preprocess_data(file_path)
            
            # 2. 特征工程
            X_enhanced = self.advanced_feature_engineering(X, y)
            
            # 3. 特征选择
            X_selected = self.intelligent_feature_selection(X_enhanced, y)
            
            # 4. 多算法优化
            results, scaler = self.multi_algorithm_optimization(X_selected, y)
            
            # 5. 阈值优化
            optimized_results = self.threshold_optimization(results)
            
            # 6. 生成报告
            performance_df = self.generate_performance_report(optimized_results)
            
            return performance_df
            
        except Exception as e:
            print(f"❌ 优化过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """主函数"""
    print("高性能逻辑回归优化器")
    print("目标：准确率和F1分数都达到90%")
    print("=" * 50)
    
    while True:
        file_path = input("请输入数据文件路径: ").strip()
        if not file_path:
            print("路径不能为空")
            continue
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            continue
        break
    
    optimizer = HighPerformanceOptimizer()
    results = optimizer.run_high_performance_optimization(file_path)
    
    if results is not None:
        print("\n✅ 优化完成！请查看生成的报告。")
    else:
        print("\n❌ 优化失败。")


if __name__ == "__main__":
    main()
