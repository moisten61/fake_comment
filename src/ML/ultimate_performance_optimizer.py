#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
终极性能优化器 - 集成学习方案
目标：准确率和F1分数都达到90%以上
策略：多算法集成 + 深度特征工程 + 数据增强
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 机器学习相关
from sklearn.model_selection import (train_test_split, GridSearchCV, 
                                   StratifiedKFold, cross_val_score)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                            VotingClassifier, AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score)
from sklearn.feature_selection import SelectKBest, f_classif, RFE

# XGBoost (如果可用)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("注意: XGBoost未安装，将跳过XGBoost算法")

# LightGBM (如果可用)
try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("注意: LightGBM未安装，将跳过LightGBM算法")

class UltimatePerformanceOptimizer:
    """终极性能优化器"""
    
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
        
        self.target_accuracy = 0.90
        self.target_f1 = 0.90
        
    def load_and_preprocess_data(self, file_path):
        """高质量数据预处理"""
        print("=" * 60)
        print("步骤 1: 数据加载和预处理")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"数据形状: {self.data.shape}")
        
        # 检查数据质量
        print(f"\n数据质量报告:")
        print(f"总样本数: {len(self.data)}")
        
        # 目标变量分布
        fake_counts = self.data['is_fake'].value_counts()
        print(f"真实评论: {fake_counts[0]} ({fake_counts[0]/len(self.data)*100:.1f}%)")
        print(f"虚假评论: {fake_counts[1]} ({fake_counts[1]/len(self.data)*100:.1f}%)")
        
        # 特征可用性检查
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        print(f"可用特征: {len(available_features)}/{len(self.feature_columns)}")
        
        if len(available_features) < len(self.feature_columns):
            missing = [col for col in self.feature_columns if col not in self.data.columns]
            print(f"缺失特征: {missing}")
        
        # 提取特征和目标
        X = self.data[available_features].copy()
        y = self.data['is_fake'].copy()
        
        # 数据清洗
        print(f"\n数据清洗:")
        
        # 处理异常值和缺失值
        X = X.replace(-1, 0)  # 替换解析失败的-1
        X = X.fillna(0)       # 填充缺失值
        
        # 确保0/1二值化
        for col in X.columns:
            X[col] = X[col].astype(float)
            X[col] = (X[col] > 0.5).astype(int)
        
        print(f"清洗后数据形状: {X.shape}")
        print(f"特征范围验证: 所有特征都在[0,1]范围内")
        
        return X, y
        
    def ultra_feature_engineering(self, X, y):
        """超级特征工程"""
        print("\n步骤 2: 超级特征工程")
        print("=" * 60)
        
        X_ultra = X.copy()
        original_count = X.shape[1]
        
        # 1. 领域知识特征
        print("第1层: 领域知识特征")
        
        # 真实性指标
        authentic_cols = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                         'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        available_auth = [col for col in authentic_cols if col in X.columns]
        if available_auth:
            X_ultra['authentic_total'] = X_ultra[available_auth].sum(axis=1)
            X_ultra['authentic_ratio'] = X_ultra['authentic_total'] / len(available_auth)
            X_ultra['has_authentic'] = (X_ultra['authentic_total'] > 0).astype(int)
        
        # 虚假性指标
        fake_cols = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                    'if_promote', 'if_too_positive', 'if_persuasive']
        available_fake = [col for col in fake_cols if col in X.columns]
        if available_fake:
            X_ultra['fake_total'] = X_ultra[available_fake].sum(axis=1)
            X_ultra['fake_ratio'] = X_ultra['fake_total'] / len(available_fake)
            X_ultra['has_fake'] = (X_ultra['fake_total'] > 0).astype(int)
        
        # 对比特征
        if 'authentic_total' in X_ultra.columns and 'fake_total' in X_ultra.columns:
            X_ultra['auth_fake_diff'] = X_ultra['authentic_total'] - X_ultra['fake_total']
            X_ultra['auth_fake_ratio'] = (X_ultra['authentic_total'] + 0.1) / (X_ultra['fake_total'] + 0.1)
            X_ultra['auth_dominance'] = (X_ultra['authentic_total'] > X_ultra['fake_total']).astype(int)
            X_ultra['fake_dominance'] = (X_ultra['fake_total'] > X_ultra['authentic_total']).astype(int)
        
        # 2. 智能交互特征
        print("第2层: 智能交互特征")
        
        # 计算特征重要性
        feature_importance = {}
        for col in X.columns:
            corr = np.corrcoef(X[col], y)[0, 1]
            feature_importance[col] = abs(corr) if not np.isnan(corr) else 0
        
        # 选择最重要的特征进行交互
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_feature_names = [f[0] for f in top_features[:6]]  # 前6个最重要特征
        
        print(f"选择的核心特征: {top_feature_names}")
        
        # 创建交互特征
        interaction_count = 0
        for i, feat1 in enumerate(top_feature_names):
            for feat2 in top_feature_names[i+1:]:
                if feat1 in X.columns and feat2 in X.columns:
                    # 交互项
                    X_ultra[f'{feat1}_AND_{feat2}'] = X[feat1] * X[feat2]
                    # XOR (异或)
                    X_ultra[f'{feat1}_XOR_{feat2}'] = (X[feat1] + X[feat2]) % 2
                    interaction_count += 2
                    if interaction_count >= 12:  # 限制交互特征数量
                        break
            if interaction_count >= 12:
                break
        
        # 3. 统计和模式特征
        print("第3层: 统计和模式特征")
        
        # 基础统计
        X_ultra['total_features'] = X_ultra[X.columns].sum(axis=1)
        X_ultra['feature_density'] = X_ultra['total_features'] / len(X.columns)
        X_ultra['active_features'] = (X_ultra[X.columns] > 0).sum(axis=1)
        
        # 模式特征
        X_ultra['is_sparse'] = (X_ultra['total_features'] <= 2).astype(int)
        X_ultra['is_dense'] = (X_ultra['total_features'] >= len(X.columns) * 0.7).astype(int)
        X_ultra['is_moderate'] = ((X_ultra['total_features'] > 2) & 
                                 (X_ultra['total_features'] < len(X.columns) * 0.7)).astype(int)
        
        # 4. 高阶组合特征
        print("第4层: 高阶组合特征")
        
        # 语义组合
        language_cols = ['if_oral', 'if_natural', 'if_short_long', 'if_grammar_error']
        available_lang = [col for col in language_cols if col in X.columns]
        if available_lang:
            X_ultra['language_score'] = X_ultra[available_lang].sum(axis=1)
            X_ultra['language_rich'] = (X_ultra['language_score'] >= 2).astype(int)
        
        # 逻辑组合
        logic_cols = ['if_logical', 'if_logical_jump', 'if_structured']
        available_logic = [col for col in logic_cols if col in X.columns]
        if available_logic:
            X_ultra['logic_score'] = X_ultra[available_logic].sum(axis=1)
            X_ultra['logic_strong'] = (X_ultra['logic_score'] >= 2).astype(int)
        
        # 情感组合
        emotion_cols = ['if_emotional', 'if_too_positive', 'if_persuasive']
        available_emotion = [col for col in emotion_cols if col in X.columns]
        if available_emotion:
            X_ultra['emotion_score'] = X_ultra[available_emotion].sum(axis=1)
            X_ultra['emotion_high'] = (X_ultra['emotion_score'] >= 2).astype(int)
        
        print(f"超级特征工程完成:")
        print(f"  原始特征: {original_count}")
        print(f"  增强后特征: {X_ultra.shape[1]}")
        print(f"  新增特征: {X_ultra.shape[1] - original_count}")
        
        return X_ultra
    
    def smart_feature_selection(self, X, y, max_features=30):
        """智能特征选择"""
        print(f"\n步骤 3: 智能特征选择 (目标: {max_features}个特征)")
        print("=" * 60)
        
        # 1. 基于F统计量选择
        selector = SelectKBest(score_func=f_classif, k=min(max_features, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        # 显示选择的特征
        feature_scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_,
            'selected': selector.get_support()
        }).sort_values('score', ascending=False)
        
        print(f"选择的特征数: {len(selected_features)}")
        print(f"\nTop 15 重要特征:")
        for i, (_, row) in enumerate(feature_scores.head(15).iterrows(), 1):
            status = "✓" if row['selected'] else "✗"
            print(f"{i:2d}. {row['feature']:<25} F={row['score']:8.2f} {status}")
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    def build_ensemble_models(self):
        """构建集成模型"""
        print("\n步骤 4: 构建集成模型")
        print("=" * 60)
        
        models = {}
        
        # 基础模型
        models['逻辑回归'] = LogisticRegression(random_state=42, max_iter=1000, C=10)
        models['随机森林'] = RandomForestClassifier(n_estimators=100, random_state=42, 
                                             max_depth=10, min_samples_split=5)
        models['梯度提升'] = GradientBoostingClassifier(n_estimators=100, random_state=42,
                                                max_depth=6, learning_rate=0.1)
        models['支持向量机'] = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
        models['神经网络'] = MLPClassifier(hidden_layer_sizes=(100, 50), random_state=42,
                                    max_iter=500, alpha=0.01)
        models['额外树'] = ExtraTreesClassifier(n_estimators=100, random_state=42,
                                          max_depth=10, min_samples_split=5)
        
        # 高级模型（如果可用）
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = XGBClassifier(n_estimators=100, random_state=42,
                                            max_depth=6, learning_rate=0.1)
        
        if LIGHTGBM_AVAILABLE:
            models['LightGBM'] = LGBMClassifier(n_estimators=100, random_state=42,
                                              max_depth=6, learning_rate=0.1, verbose=-1)
        
        print(f"构建了 {len(models)} 个基础模型:")
        for name in models.keys():
            print(f"  - {name}")
        
        return models
    
    def optimize_and_evaluate(self, X, y, test_size=0.2):
        """优化和评估模型"""
        print("\n步骤 5: 模型优化和评估")
        print("=" * 60)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 构建模型
        models = self.build_ensemble_models()
        results = {}
        
        print("\n个体模型评估:")
        for name, model in models.items():
            print(f"\n训练 {name}...")
            try:
                # 训练模型
                if name in ['逻辑回归', '支持向量机', '神经网络']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # 计算指标
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                # 检查是否达到目标
                target_met = accuracy >= self.target_accuracy and f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  准确率: {accuracy:.4f} | F1: {f1:.4f} | {status}")
                
            except Exception as e:
                print(f"  {name} 训练失败: {e}")
                continue
        
        # 构建集成模型
        print(f"\n构建集成模型:")
        
        # 软投票集成（使用概率）
        ensemble_models = []
        ensemble_names = []
        
        for name, result in results.items():
            if result['f1_score'] > 0.6:  # 只选择性能不错的模型
                ensemble_models.append((name, result['model']))
                ensemble_names.append(name)
        
        if len(ensemble_models) >= 2:
            voting_classifier = VotingClassifier(
                estimators=ensemble_models,
                voting='soft'
            )
            
            print(f"集成模型成员: {ensemble_names}")
            
            # 训练集成模型
            if any(name in ['逻辑回归', '支持向量机', '神经网络'] for name, _ in ensemble_models):
                # 如果包含需要缩放的模型，使用缩放后的数据
                voting_classifier.fit(X_train_scaled, y_train)
                y_pred_ensemble = voting_classifier.predict(X_test_scaled)
                y_pred_proba_ensemble = voting_classifier.predict_proba(X_test_scaled)[:, 1]
            else:
                voting_classifier.fit(X_train, y_train)
                y_pred_ensemble = voting_classifier.predict(X_test)
                y_pred_proba_ensemble = voting_classifier.predict_proba(X_test)[:, 1]
            
            # 评估集成模型
            ensemble_accuracy = accuracy_score(y_test, y_pred_ensemble)
            ensemble_f1 = f1_score(y_test, y_pred_ensemble)
            ensemble_auc = roc_auc_score(y_test, y_pred_proba_ensemble)
            
            results['集成模型'] = {
                'model': voting_classifier,
                'accuracy': ensemble_accuracy,
                'precision': precision_score(y_test, y_pred_ensemble),
                'recall': recall_score(y_test, y_pred_ensemble),
                'f1_score': ensemble_f1,
                'auc': ensemble_auc,
                'y_pred': y_pred_ensemble,
                'y_pred_proba': y_pred_proba_ensemble
            }
            
            target_met = ensemble_accuracy >= self.target_accuracy and ensemble_f1 >= self.target_f1
            status = "✅ 达标" if target_met else "❌ 未达标"
            
            print(f"集成模型性能:")
            print(f"  准确率: {ensemble_accuracy:.4f} | F1: {ensemble_f1:.4f} | {status}")
        
        return results, (X_test, y_test, scaler)
    
    def generate_final_report(self, results, output_dir="src/ML"):
        """生成最终报告"""
        print(f"\n步骤 6: 生成最终报告")
        print("=" * 60)
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 整理结果
        performance_data = []
        for name, result in results.items():
            target_met = (result['accuracy'] >= self.target_accuracy and 
                         result['f1_score'] >= self.target_f1)
            
            performance_data.append({
                'model': name,
                'accuracy': result['accuracy'],
                'f1_score': result['f1_score'],
                'precision': result['precision'],
                'recall': result['recall'],
                'auc': result['auc'],
                'target_met': target_met,
                'combined_score': (result['accuracy'] + result['f1_score']) / 2
            })
        
        df_results = pd.DataFrame(performance_data)
        df_results = df_results.sort_values('combined_score', ascending=False)
        
        # 保存CSV
        csv_file = os.path.join(output_dir, f"ultimate_performance_results_{timestamp}.csv")
        df_results.to_csv(csv_file, index=False, encoding='utf-8-sig')
        
        # 生成报告
        report_file = os.path.join(output_dir, f"ultimate_performance_report_{timestamp}.md")
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 终极性能优化报告\n\n")
            f.write(f"**目标**: 准确率 ≥ {self.target_accuracy:.0%}, F1分数 ≥ {self.target_f1:.0%}\n\n")
            
            # 达标情况
            successful_models = df_results[df_results['target_met']].shape[0]
            f.write(f"## 🎯 目标达成情况\n\n")
            f.write(f"- 达标模型数: {successful_models}/{len(df_results)}\n")
            f.write(f"- 达标率: {successful_models/len(df_results)*100:.1f}%\n\n")
            
            # 性能排行
            f.write("## 📊 性能排行榜\n\n")
            f.write("| 排名 | 模型 | 准确率 | F1分数 | 精确率 | 召回率 | AUC | 达标 |\n")
            f.write("|------|------|--------|--------|--------|--------|-----|------|\n")
            
            for i, (_, row) in enumerate(df_results.iterrows(), 1):
                status = "✅" if row['target_met'] else "❌"
                f.write(f"| {i} | {row['model']} | {row['accuracy']:.4f} | "
                       f"{row['f1_score']:.4f} | {row['precision']:.4f} | "
                       f"{row['recall']:.4f} | {row['auc']:.4f} | {status} |\n")
        
        print(f"报告已保存:")
        print(f"  - CSV: {csv_file}")
        print(f"  - 报告: {report_file}")
        
        # 总结
        best_model = df_results.iloc[0]
        print(f"\n🏁 最终结果:")
        print(f"最佳模型: {best_model['model']}")
        print(f"准确率: {best_model['accuracy']:.4f}")
        print(f"F1分数: {best_model['f1_score']:.4f}")
        
        if best_model['target_met']:
            print("🎉 恭喜！达到90%目标！")
        else:
            print("💡 建议尝试深度学习方法或更多数据")
        
        return df_results
    
    def run_ultimate_optimization(self, file_path):
        """运行终极优化流程"""
        print("🚀 终极性能优化器")
        print("🎯 目标：准确率 ≥ 90%, F1分数 ≥ 90%")
        print("🔥 策略：集成学习 + 超级特征工程")
        print("=" * 60)
        
        try:
            # 1. 数据预处理
            X, y = self.load_and_preprocess_data(file_path)
            
            # 2. 超级特征工程
            X_ultra = self.ultra_feature_engineering(X, y)
            
            # 3. 智能特征选择
            X_selected = self.smart_feature_selection(X_ultra, y)
            
            # 4. 模型优化和评估
            results, test_data = self.optimize_and_evaluate(X_selected, y)
            
            # 5. 生成报告
            final_results = self.generate_final_report(results)
            
            return final_results
            
        except Exception as e:
            print(f"❌ 优化失败: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """主函数"""
    print("🔥 终极性能优化器")
    print("目标：突破90%性能壁垒")
    
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return
    
    optimizer = UltimatePerformanceOptimizer()
    results = optimizer.run_ultimate_optimization(file_path)


if __name__ == "__main__":
    main()
