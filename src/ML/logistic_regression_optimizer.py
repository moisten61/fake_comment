#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逻辑回归优化器 - AI虚假评论检测
通过超参数调优和特征工程提升性能到90%以上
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
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

# 数据处理
from scipy.stats import uniform, loguniform
from sklearn.utils.class_weight import compute_class_weight

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class LogisticRegressionOptimizer:
    """逻辑回归优化器类"""
    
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
        
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.scaler = None
        self.feature_selector = None
        
    def load_and_preprocess_data(self, file_path):
        """加载和预处理数据"""
        print("=" * 60)
        print("步骤 1: 数据加载和预处理")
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
            print(f"警告：缺少特征列: {missing_features}")
            self.feature_columns = [col for col in self.feature_columns if col in self.data.columns]
        
        print(f"使用特征数量: {len(self.feature_columns)}")
        
        # 提取特征和目标
        X = self.data[self.feature_columns].copy()
        y = self.data['is_fake'].copy()
        
        # 处理缺失值
        missing_count = X.isnull().sum().sum()
        if missing_count > 0:
            print(f"处理 {missing_count} 个缺失值")
            X = X.fillna(X.mode().iloc[0])
        
        # 确保数值类型
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        
        print(f"预处理完成，特征矩阵形状: {X.shape}")
        return X, y
    
    def create_advanced_features(self, X, y):
        """创建高级特征工程（基于统计学原理）"""
        print("\n步骤 2: 高级特征工程（基于统计学原理）")
        print("=" * 60)
        
        # 导入高级特征工程模块
        try:
            from advanced_feature_engineering import AdvancedFeatureEngineer
        except ImportError:
            print("无法导入高级特征工程模块，使用基础特征工程")
            return self.create_basic_features(X)
        
        # 创建高级特征工程器
        engineer = AdvancedFeatureEngineer(
            correlation_threshold=0.1,  # 降低阈值以保留更多特征
            vif_threshold=10
        )
        
        # 执行综合特征工程
        X_enhanced = engineer.comprehensive_feature_engineering(
            X, y,
            remove_low_variance=True,    # 删除低方差特征
            use_correlation=True,        # 相关性筛选
            use_chi_square=True,         # 卡方检验
            use_embedded=True,           # L1正则化嵌入法
            create_polynomial=True,      # 创建交互特征
            create_binning=False,        # 不使用分箱（已是0/1特征）
            check_vif=True              # VIF多重共线性检测
        )
        
        # 保存特征重要性信息
        self.feature_importance_summary = engineer.get_feature_importance_summary()
        
        return X_enhanced
    
    def create_basic_features(self, X):
        """基础特征工程（备用方案）"""
        print("使用基础特征工程策略")
        
        X_enhanced = X.copy()
        
        # 1. 特征组合 - 真实性相关特征
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        available_authentic = [f for f in authentic_features if f in X.columns]
        if available_authentic:
            X_enhanced['authentic_score'] = X_enhanced[available_authentic].sum(axis=1)
        
        # 2. 特征组合 - 虚假性相关特征  
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        available_fake = [f for f in fake_features if f in X.columns]
        if available_fake:
            X_enhanced['fake_score'] = X_enhanced[available_fake].sum(axis=1)
        
        # 3. 特征比值
        if 'authentic_score' in X_enhanced.columns and 'fake_score' in X_enhanced.columns:
            X_enhanced['authentic_fake_ratio'] = (X_enhanced['authentic_score'] + 1) / (X_enhanced['fake_score'] + 1)
        
        print(f"原始特征: {X.shape[1]}")
        print(f"增强后特征: {X_enhanced.shape[1]}")
        
        return X_enhanced
    
    def optimize_hyperparameters(self, X, y, cv_folds=5, n_iter=100):
        """超参数优化"""
        print(f"\n步骤 3: 超参数优化 (CV={cv_folds}折, 迭代={n_iter}次)")
        print("=" * 60)
        
        # 计算类别权重
        class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
        weight_dict = {0: class_weights[0], 1: class_weights[1]}
        
        # 定义超参数搜索空间
        param_distributions = {
            'classifier__C': loguniform(0.001, 100),  # 正则化强度
            'classifier__penalty': ['l1', 'l2', 'elasticnet'],  # 正则化类型
            'classifier__l1_ratio': uniform(0, 1),  # ElasticNet混合比例
            'classifier__solver': ['liblinear', 'saga'],  # 求解器
            'classifier__max_iter': [1000, 2000, 3000],  # 最大迭代次数
            'classifier__class_weight': [None, 'balanced', weight_dict],  # 类别权重
            'scaler': [StandardScaler(), RobustScaler(), MinMaxScaler()],  # 标准化方法
            'feature_selector__k': range(10, min(30, X.shape[1] + 1))  # 特征选择数量
        }
        
        # 创建管道
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('feature_selector', SelectKBest(f_classif, k=20)),
            ('classifier', LogisticRegression(random_state=42))
        ])
        
        # 分层交叉验证
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # 随机搜索
        print("开始随机搜索优化...")
        random_search = RandomizedSearchCV(
            pipeline, 
            param_distributions, 
            n_iter=n_iter,
            cv=cv, 
            scoring='f1',  # 使用F1分数作为优化目标
            n_jobs=-1, 
            random_state=42,
            verbose=1
        )
        
        random_search.fit(X, y)
        
        print(f"最佳F1分数: {random_search.best_score_:.4f}")
        print(f"最佳参数: {random_search.best_params_}")
        
        # 进一步网格搜索优化
        print("\n进行精细网格搜索...")
        best_params = random_search.best_params_
        
        # 围绕最佳参数进行精细搜索
        fine_tune_params = {
            'classifier__C': [best_params['classifier__C'] * 0.5, 
                            best_params['classifier__C'], 
                            best_params['classifier__C'] * 2],
            'classifier__penalty': [best_params['classifier__penalty']],
            'classifier__solver': [best_params['classifier__solver']],
            'classifier__max_iter': [best_params['classifier__max_iter']],
            'classifier__class_weight': [best_params['classifier__class_weight']],
            'scaler': [best_params['scaler']],
            'feature_selector__k': [max(5, best_params['feature_selector__k'] - 2),
                                  best_params['feature_selector__k'],
                                  min(X.shape[1], best_params['feature_selector__k'] + 2)]
        }
        
        # 如果使用elasticnet，添加l1_ratio参数
        if best_params['classifier__penalty'] == 'elasticnet':
            fine_tune_params['classifier__l1_ratio'] = [best_params['classifier__l1_ratio']]
        
        grid_search = GridSearchCV(
            pipeline, 
            fine_tune_params, 
            cv=cv, 
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        self.best_model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        
        print(f"精细调优后最佳F1分数: {self.best_score:.4f}")
        print(f"最终最佳参数: {self.best_params}")
        
        return grid_search
    
    def evaluate_model(self, X, y, test_size=0.2):
        """全面评估模型"""
        print(f"\n步骤 4: 模型评估")
        print("=" * 60)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # 训练最佳模型
        self.best_model.fit(X_train, y_train)
        
        # 预测
        y_pred = self.best_model.predict(X_test)
        y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        # 计算指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        # 交叉验证
        cv_scores = cross_val_score(self.best_model, X, y, cv=5, scoring='accuracy')
        cv_f1_scores = cross_val_score(self.best_model, X, y, cv=5, scoring='f1')
        
        # 综合性能分数 (准确率、F1、AUC的加权平均)
        综合性能 = (accuracy * 0.4 + f1 * 0.4 + auc * 0.2)
        
        print(f"测试集结果:")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  精确率: {precision:.4f}")
        print(f"  召回率: {recall:.4f}")
        print(f"  F1分数: {f1:.4f}")
        print(f"  AUC: {auc:.4f}")
        print(f"  综合性能: {综合性能:.4f}")
        
        print(f"\n交叉验证结果:")
        print(f"  准确率: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        print(f"  F1分数: {cv_f1_scores.mean():.4f} (±{cv_f1_scores.std():.4f})")
        
        # 检查是否达到90%目标
        target_performance = 0.90
        if 综合性能 >= target_performance:
            print(f"\n🎉 恭喜！综合性能 {综合性能:.4f} 已达到 {target_performance:.1%} 的目标！")
        else:
            print(f"\n⚠️  综合性能 {综合性能:.4f} 未达到 {target_performance:.1%} 目标，差距: {target_performance - 综合性能:.4f}")
        
        # 存储评估结果
        self.evaluation_results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'comprehensive_performance': 综合性能,
            'cv_accuracy_mean': cv_scores.mean(),
            'cv_accuracy_std': cv_scores.std(),
            'cv_f1_mean': cv_f1_scores.mean(),
            'cv_f1_std': cv_f1_scores.std(),
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        return self.evaluation_results
    
    def analyze_feature_importance(self, X_enhanced):
        """分析特征重要性"""
        print(f"\n步骤 5: 特征重要性分析")
        print("=" * 60)
        
        # 获取特征选择器选择的特征
        selected_features_mask = self.best_model.named_steps['feature_selector'].get_support()
        
        # 获取特征名称（使用增强特征的列名）
        if hasattr(X_enhanced, 'columns'):
            feature_names = np.array(X_enhanced.columns)
        else:
            feature_names = np.array([f'feature_{i}' for i in range(X_enhanced.shape[1])])
        
        selected_features = feature_names[selected_features_mask]
        
        # 获取逻辑回归系数
        coefficients = self.best_model.named_steps['classifier'].coef_[0]
        
        # 创建特征重要性DataFrame
        feature_importance = pd.DataFrame({
            'feature': selected_features,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        }).sort_values('abs_coefficient', ascending=False)
        
        print(f"选择的特征数量: {len(selected_features)}")
        print(f"\n前10个重要特征:")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            direction = "促进虚假" if row['coefficient'] > 0 else "促进真实"
            print(f"{i:2d}. {row['feature']:<25} 系数: {row['coefficient']:7.4f} ({direction})")
        
        self.feature_importance = feature_importance
        return feature_importance
    
    def create_visualizations(self, output_dir="src/ML"):
        """创建可视化图表"""
        print(f"\n步骤 6: 生成可视化图表")
        print("=" * 60)
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 设置图表样式
        plt.style.use('default')
        
        # 1. 混淆矩阵
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 混淆矩阵
        cm = confusion_matrix(self.evaluation_results['y_test'], self.evaluation_results['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['真实', '虚假'], yticklabels=['真实', '虚假'], ax=axes[0,0])
        axes[0,0].set_title('混淆矩阵')
        axes[0,0].set_ylabel('实际标签')
        axes[0,0].set_xlabel('预测标签')
        
        # ROC曲线
        fpr, tpr, _ = roc_curve(self.evaluation_results['y_test'], self.evaluation_results['y_pred_proba'])
        axes[0,1].plot(fpr, tpr, 'b-', label=f'AUC = {self.evaluation_results["auc"]:.4f}')
        axes[0,1].plot([0, 1], [0, 1], 'r--')
        axes[0,1].set_xlabel('假阳性率')
        axes[0,1].set_ylabel('真阳性率')
        axes[0,1].set_title('ROC曲线')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 特征重要性
        top_features = self.feature_importance.head(15)
        colors = ['red' if x > 0 else 'blue' for x in top_features['coefficient']]
        axes[1,0].barh(range(len(top_features)), top_features['coefficient'], color=colors, alpha=0.7)
        axes[1,0].set_yticks(range(len(top_features)))
        axes[1,0].set_yticklabels(top_features['feature'], fontsize=8)
        axes[1,0].set_xlabel('逻辑回归系数')
        axes[1,0].set_title('特征重要性 (红色促进虚假，蓝色促进真实)')
        axes[1,0].grid(True, alpha=0.3)
        
        # 性能指标雷达图
        metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC']
        values = [
            self.evaluation_results['accuracy'],
            self.evaluation_results['precision'],
            self.evaluation_results['recall'],
            self.evaluation_results['f1_score'],
            self.evaluation_results['auc']
        ]
        
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        values += values[:1]  # 闭合图形
        angles += angles[:1]
        
        axes[1,1].plot(angles, values, 'o-', linewidth=2, color='green', alpha=0.7)
        axes[1,1].fill(angles, values, color='green', alpha=0.25)
        axes[1,1].set_xticks(angles[:-1])
        axes[1,1].set_xticklabels(metrics)
        axes[1,1].set_ylim(0, 1)
        axes[1,1].set_title('性能指标雷达图')
        axes[1,1].grid(True)
        
        plt.tight_layout()
        
        # 保存图表
        plot_file = os.path.join(output_dir, f"logistic_regression_analysis_{timestamp}.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"可视化图表已保存: {plot_file}")
        return plot_file
    
    def generate_report(self, output_dir="src/ML"):
        """生成详细报告"""
        print(f"\n步骤 7: 生成分析报告")
        print("=" * 60)
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 生成报告
        report_file = os.path.join(output_dir, f"logistic_regression_optimization_report_{timestamp}.md")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 逻辑回归优化分析报告\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 数据集信息
            f.write("## 1. 数据集信息\n\n")
            f.write(f"- 总样本数: {len(self.data)}\n")
            f.write(f"- 原始特征数: {len(self.feature_columns)}\n")
            f.write(f"- 增强后特征数: 待补充\n")
            f.write(f"- 真实评论: {sum(self.data['is_fake'] == 0)} 个\n")
            f.write(f"- 虚假评论: {sum(self.data['is_fake'] == 1)} 个\n\n")
            
            # 优化参数
            f.write("## 2. 最佳超参数\n\n")
            for param, value in self.best_params.items():
                f.write(f"- {param}: {value}\n")
            f.write("\n")
            
            # 性能结果
            f.write("## 3. 性能评估结果\n\n")
            results = self.evaluation_results
            f.write("### 测试集性能\n\n")
            f.write(f"- **准确率**: {results['accuracy']:.4f}\n")
            f.write(f"- **精确率**: {results['precision']:.4f}\n")
            f.write(f"- **召回率**: {results['recall']:.4f}\n")
            f.write(f"- **F1分数**: {results['f1_score']:.4f}\n")
            f.write(f"- **AUC**: {results['auc']:.4f}\n")
            f.write(f"- **综合性能**: {results['comprehensive_performance']:.4f}\n\n")
            
            f.write("### 交叉验证结果\n\n")
            f.write(f"- **准确率**: {results['cv_accuracy_mean']:.4f} (±{results['cv_accuracy_std']:.4f})\n")
            f.write(f"- **F1分数**: {results['cv_f1_mean']:.4f} (±{results['cv_f1_std']:.4f})\n\n")
            
            # 目标达成情况
            target = 0.90
            performance = results['comprehensive_performance']
            if performance >= target:
                f.write(f"### 🎉 目标达成情况\n\n")
                f.write(f"✅ **综合性能 {performance:.4f} 已达到 {target:.1%} 目标！**\n\n")
            else:
                f.write(f"### ⚠️ 目标达成情况\n\n")
                f.write(f"❌ 综合性能 {performance:.4f} 未达到 {target:.1%} 目标\n")
                f.write(f"差距: {target - performance:.4f}\n\n")
            
            # 特征重要性
            f.write("## 4. 特征重要性分析\n\n")
            f.write("### 前15个重要特征\n\n")
            f.write("| 排名 | 特征名称 | 系数 | 影响方向 |\n")
            f.write("|------|----------|------|----------|\n")
            
            for i, (_, row) in enumerate(self.feature_importance.head(15).iterrows(), 1):
                direction = "促进虚假" if row['coefficient'] > 0 else "促进真实"
                f.write(f"| {i} | {row['feature']} | {row['coefficient']:.4f} | {direction} |\n")
            
            f.write("\n")
            
            # 模型解释
            f.write("## 5. 模型解释\n\n")
            f.write("### 关键发现\n\n")
            
            # 分析促进虚假的特征
            fake_promoting = self.feature_importance[self.feature_importance['coefficient'] > 0].head(5)
            f.write("**促进虚假评论的特征:**\n")
            for _, row in fake_promoting.iterrows():
                f.write(f"- {row['feature']}: 系数 {row['coefficient']:.4f}\n")
            f.write("\n")
            
            # 分析促进真实的特征
            real_promoting = self.feature_importance[self.feature_importance['coefficient'] < 0].head(5)
            f.write("**促进真实评论的特征:**\n")
            for _, row in real_promoting.iterrows():
                f.write(f"- {row['feature']}: 系数 {row['coefficient']:.4f}\n")
            f.write("\n")
            
            # 优化建议
            f.write("## 6. 优化建议\n\n")
            if performance < target:
                f.write("### 进一步提升性能的建议:\n\n")
                f.write("1. **数据增强**: 收集更多样本，特别是边界案例\n")
                f.write("2. **特征工程**: 尝试更复杂的特征组合和交互项\n")
                f.write("3. **集成方法**: 考虑使用投票或堆叠集成\n")
                f.write("4. **阈值优化**: 调整分类阈值以平衡精确率和召回率\n")
                f.write("5. **数据清洗**: 检查并处理可能的标注错误\n\n")
            else:
                f.write("### 模型已达到目标性能！\n\n")
                f.write("1. **模型部署**: 可以考虑将模型投入生产使用\n")
                f.write("2. **持续监控**: 定期评估模型在新数据上的性能\n")
                f.write("3. **模型更新**: 根据新数据定期重新训练模型\n\n")
        
        print(f"详细报告已保存: {report_file}")
        return report_file
    
    def run_optimization(self, file_path, test_size=0.2, cv_folds=5, n_iter=100):
        """运行完整的优化流程"""
        print("🚀 开始逻辑回归优化流程")
        print("目标：综合性能达到90%以上")
        print()
        
        try:
            # 1. 加载和预处理数据
            X, y = self.load_and_preprocess_data(file_path)
            
            # 2. 特征工程
            X_enhanced = self.create_advanced_features(X, y)
            
            # 3. 超参数优化
            grid_search = self.optimize_hyperparameters(X_enhanced, y, cv_folds, n_iter)
            
            # 4. 模型评估
            results = self.evaluate_model(X_enhanced, y, test_size)
            
            # 5. 特征重要性分析
            self.analyze_feature_importance(X_enhanced)
            
            # 6. 创建可视化
            self.create_visualizations()
            
            # 7. 生成报告
            self.generate_report()
            
            # 8. 总结
            print("\n" + "="*60)
            print("优化完成！结果总结:")
            print("="*60)
            print(f"综合性能: {results['comprehensive_performance']:.4f}")
            print(f"准确率: {results['accuracy']:.4f}")
            print(f"F1分数: {results['f1_score']:.4f}")
            print(f"AUC: {results['auc']:.4f}")
            
            if results['comprehensive_performance'] >= 0.90:
                print("🎉 恭喜！已达到90%性能目标！")
            else:
                print(f"⚠️ 距离90%目标还差: {0.90 - results['comprehensive_performance']:.4f}")
            
            return results
            
        except Exception as e:
            print(f"优化过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """主函数"""
    print("逻辑回归优化器 - AI虚假评论检测")
    print("="*60)
    
    # 交互式输入
    while True:
        file_path = input("请输入数据文件路径: ").strip()
        if not file_path:
            print("路径不能为空")
            continue
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            continue
        break
    
    # 创建优化器并运行
    optimizer = LogisticRegressionOptimizer()
    results = optimizer.run_optimization(file_path)
    
    if results:
        print("\n优化完成！请查看生成的报告和可视化图表。")
    else:
        print("\n优化失败，请检查数据文件和错误信息。")


if __name__ == "__main__":
    main()
