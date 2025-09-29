#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级特征工程模块 - 基于统计学原理的特征优化
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import (VarianceThreshold, SelectKBest, chi2, 
                                     f_classif, RFE)
from sklearn.preprocessing import (StandardScaler, PolynomialFeatures, 
                                 KBinsDiscretizer, LabelEncoder)
from sklearn.linear_model import LogisticRegression
from scipy.stats import pearsonr, chi2_contingency
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

class AdvancedFeatureEngineer:
    """高级特征工程类"""
    
    def __init__(self, correlation_threshold=0.3, vif_threshold=10):
        """
        初始化特征工程器
        
        Args:
            correlation_threshold: 皮尔逊相关系数阈值
            vif_threshold: 方差膨胀因子阈值
        """
        self.correlation_threshold = correlation_threshold
        self.vif_threshold = vif_threshold
        self.feature_importance_scores = {}
        self.selected_features = []
        self.engineered_features = []
        
    def remove_low_variance_features(self, X, threshold=0.01):
        """
        1. 删除低方差特征
        """
        print("步骤1: 删除低方差特征")
        print("-" * 40)
        
        selector = VarianceThreshold(threshold=threshold)
        X_filtered = selector.fit_transform(X)
        
        # 获取保留的特征名
        if hasattr(X, 'columns'):
            kept_features = X.columns[selector.get_support()].tolist()
            removed_features = X.columns[~selector.get_support()].tolist()
            X_filtered = pd.DataFrame(X_filtered, columns=kept_features, index=X.index)
        else:
            kept_features = [f'feature_{i}' for i in range(X_filtered.shape[1])]
            removed_features = []
            X_filtered = pd.DataFrame(X_filtered, columns=kept_features)
        
        print(f"原始特征数: {X.shape[1]}")
        print(f"保留特征数: {X_filtered.shape[1]}")
        print(f"删除特征数: {len(removed_features)}")
        if removed_features:
            print(f"删除的特征: {removed_features}")
        
        return X_filtered
    
    def correlation_feature_selection(self, X, y):
        """
        2. 基于相关性的特征选择
        """
        print(f"\n步骤2: 基于相关性的特征选择 (阈值: {self.correlation_threshold})")
        print("-" * 40)
        
        correlations = {}
        selected_features = []
        
        for feature in X.columns:
            # 计算皮尔逊相关系数
            corr, p_value = pearsonr(X[feature], y)
            correlations[feature] = {
                'correlation': abs(corr),
                'p_value': p_value,
                'raw_correlation': corr
            }
            
            # 选择高相关性特征
            if abs(corr) >= self.correlation_threshold:
                selected_features.append(feature)
        
        # 创建相关性DataFrame用于分析
        corr_df = pd.DataFrame(correlations).T
        corr_df = corr_df.sort_values('correlation', ascending=False)
        
        print(f"相关性统计:")
        print(f"高相关特征数 (|r|≥{self.correlation_threshold}): {len(selected_features)}")
        print(f"低相关特征数: {len(X.columns) - len(selected_features)}")
        
        print(f"\nTop 10 相关性特征:")
        for i, (feature, data) in enumerate(corr_df.head(10).iterrows(), 1):
            direction = "正相关" if data['raw_correlation'] > 0 else "负相关"
            print(f"{i:2d}. {feature:<20} r={data['raw_correlation']:6.3f} ({direction})")
        
        # 保存相关性信息
        self.feature_importance_scores['correlation'] = corr_df
        
        if selected_features:
            return X[selected_features]
        else:
            print("警告: 没有特征满足相关性阈值，保留所有特征")
            return X
    
    def chi_square_feature_selection(self, X, y, k=15):
        """
        3. 卡方检验特征选择（适用于离散特征）
        """
        print(f"\n步骤3: 卡方检验特征选择 (Top-{k})")
        print("-" * 40)
        
        # 由于我们的特征是0/1编码，适合卡方检验
        selector = SelectKBest(score_func=chi2, k=min(k, X.shape[1]))
        
        try:
            X_selected = selector.fit_transform(X, y)
            
            # 获取选择的特征
            selected_mask = selector.get_support()
            selected_features = X.columns[selected_mask].tolist()
            scores = selector.scores_
            
            # 创建特征重要性DataFrame
            feature_scores = pd.DataFrame({
                'feature': X.columns,
                'chi2_score': scores,
                'selected': selected_mask
            }).sort_values('chi2_score', ascending=False)
            
            print(f"选择的特征数: {len(selected_features)}")
            print(f"\nTop 10 卡方得分:")
            for i, (_, row) in enumerate(feature_scores.head(10).iterrows(), 1):
                status = "✓" if row['selected'] else "✗"
                print(f"{i:2d}. {row['feature']:<20} χ²={row['chi2_score']:8.2f} {status}")
            
            # 保存卡方检验信息
            self.feature_importance_scores['chi2'] = feature_scores
            
            return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
            
        except Exception as e:
            print(f"卡方检验失败: {e}")
            print("使用F统计量作为备选方法")
            return self.f_statistic_selection(X, y, k)
    
    def f_statistic_selection(self, X, y, k=15):
        """
        备选方法：F统计量特征选择
        """
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        
        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    def embedded_feature_selection(self, X, y, C=1.0):
        """
        4. 嵌入法特征选择（基于L1正则化）
        """
        print(f"\n步骤4: 嵌入法特征选择 (L1正则化)")
        print("-" * 40)
        
        # 使用L1正则化逻辑回归
        lr_l1 = LogisticRegression(penalty='l1', solver='liblinear', C=C, 
                                  random_state=42, max_iter=1000)
        lr_l1.fit(X, y)
        
        # 获取特征系数
        coefficients = lr_l1.coef_[0]
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        }).sort_values('abs_coefficient', ascending=False)
        
        # 选择非零系数的特征
        selected_features = feature_importance[feature_importance['abs_coefficient'] > 1e-6]['feature'].tolist()
        
        print(f"L1正则化后保留特征数: {len(selected_features)}")
        print(f"剔除特征数: {X.shape[1] - len(selected_features)}")
        
        print(f"\nTop 10 重要特征 (按系数绝对值):")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            direction = "促进虚假" if row['coefficient'] > 0 else "促进真实"
            print(f"{i:2d}. {row['feature']:<20} coef={row['coefficient']:7.4f} ({direction})")
        
        # 保存L1正则化信息
        self.feature_importance_scores['l1_regularization'] = feature_importance
        
        if selected_features:
            return X[selected_features]
        else:
            print("警告: L1正则化后无特征保留，保留原特征")
            return X
    
    def create_polynomial_features(self, X, degree=2, interaction_only=True):
        """
        5. 创建多项式特征（交互项）
        """
        print(f"\n步骤5: 创建多项式特征 (degree={degree})")
        print("-" * 40)
        
        # 限制特征数量，避免维度爆炸
        if X.shape[1] > 10:
            print(f"特征数量过多({X.shape[1]})，只对前10个重要特征创建交互项")
            # 基于之前的重要性分析选择特征
            if 'correlation' in self.feature_importance_scores:
                top_features = self.feature_importance_scores['correlation'].head(10).index.tolist()
                X_for_poly = X[[col for col in top_features if col in X.columns]]
            else:
                X_for_poly = X.iloc[:, :10]
        else:
            X_for_poly = X
        
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, 
                                include_bias=False)
        X_poly = poly.fit_transform(X_for_poly)
        
        # 获取多项式特征名
        poly_feature_names = poly.get_feature_names_out(X_for_poly.columns)
        
        # 创建完整的特征矩阵（原特征 + 多项式特征）
        X_original_df = pd.DataFrame(X, columns=X.columns, index=X.index)
        X_poly_df = pd.DataFrame(X_poly, columns=poly_feature_names, index=X.index)
        
        # 只保留新增的交互特征（移除原始特征的重复）
        new_features = [col for col in poly_feature_names if col not in X.columns]
        X_new_poly = X_poly_df[new_features]
        
        # 合并原特征和新特征
        X_enhanced = pd.concat([X_original_df, X_new_poly], axis=1)
        
        print(f"原始特征数: {X.shape[1]}")
        print(f"新增交互特征数: {len(new_features)}")
        print(f"总特征数: {X_enhanced.shape[1]}")
        
        if len(new_features) > 0:
            print(f"\n新增的交互特征示例:")
            for i, feature in enumerate(new_features[:5], 1):
                print(f"{i}. {feature}")
        
        return X_enhanced
    
    def create_binned_features(self, X, n_bins=5, strategy='quantile'):
        """
        6. 分箱特征（对于连续型特征）
        """
        print(f"\n步骤6: 创建分箱特征 (n_bins={n_bins}, strategy={strategy})")
        print("-" * 40)
        
        X_binned = X.copy()
        
        # 识别可能需要分箱的特征（有较多唯一值的特征）
        candidates_for_binning = []
        for col in X.columns:
            unique_count = X[col].nunique()
            if unique_count > 2:  # 不是简单的0/1特征
                candidates_for_binning.append(col)
        
        if not candidates_for_binning:
            print("所有特征都是二元特征，跳过分箱步骤")
            return X_binned
        
        print(f"需要分箱的特征: {candidates_for_binning}")
        
        # 对候选特征进行分箱
        discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy=strategy)
        
        for col in candidates_for_binning:
            try:
                # 创建分箱特征
                X_col_binned = discretizer.fit_transform(X[[col]])
                X_binned[f'{col}_binned'] = X_col_binned.flatten()
                
                print(f"  {col} -> {col}_binned (分为{n_bins}个区间)")
                
            except Exception as e:
                print(f"  {col} 分箱失败: {e}")
        
        print(f"分箱后特征数: {X_binned.shape[1]}")
        return X_binned
    
    def check_multicollinearity(self, X):
        """
        7. 检测和处理多重共线性
        """
        print(f"\n步骤7: 多重共线性检测 (VIF阈值: {self.vif_threshold})")
        print("-" * 40)
        
        if X.shape[1] > 20:
            print(f"特征数量过多({X.shape[1]})，跳过VIF计算以避免计算复杂度")
            return X
        
        try:
            # 计算VIF
            vif_data = pd.DataFrame()
            vif_data["Feature"] = X.columns
            vif_data["VIF"] = [variance_inflation_factor(X.values, i) 
                              for i in range(X.shape[1])]
            
            vif_data = vif_data.sort_values('VIF', ascending=False)
            
            # 找出高VIF的特征
            high_vif_features = vif_data[vif_data['VIF'] > self.vif_threshold]['Feature'].tolist()
            
            print(f"VIF统计:")
            print(f"高共线性特征数 (VIF>{self.vif_threshold}): {len(high_vif_features)}")
            
            print(f"\nTop 10 VIF值:")
            for i, (_, row) in enumerate(vif_data.head(10).iterrows(), 1):
                status = "⚠️" if row['VIF'] > self.vif_threshold else "✓"
                print(f"{i:2d}. {row['Feature']:<20} VIF={row['VIF']:8.2f} {status}")
            
            # 移除高VIF特征（保留VIF最低的）
            if high_vif_features:
                print(f"\n移除高共线性特征: {high_vif_features}")
                features_to_keep = [col for col in X.columns if col not in high_vif_features]
                return X[features_to_keep]
            else:
                print("没有发现严重的多重共线性")
                return X
                
        except Exception as e:
            print(f"VIF计算失败: {e}")
            print("跳过多重共线性检测")
            return X
    
    def comprehensive_feature_engineering(self, X, y, 
                                        remove_low_variance=True,
                                        use_correlation=True,
                                        use_chi_square=True,
                                        use_embedded=True,
                                        create_polynomial=True,
                                        create_binning=False,
                                        check_vif=True):
        """
        综合特征工程流水线
        """
        print("=" * 60)
        print("高级特征工程流水线")
        print("=" * 60)
        
        X_processed = X.copy()
        
        # 1. 删除低方差特征
        if remove_low_variance:
            X_processed = self.remove_low_variance_features(X_processed)
        
        # 2. 基于相关性的特征选择
        if use_correlation:
            X_processed = self.correlation_feature_selection(X_processed, y)
        
        # 3. 卡方检验特征选择
        if use_chi_square and X_processed.shape[1] > 5:
            k = min(15, X_processed.shape[1])
            X_processed = self.chi_square_feature_selection(X_processed, y, k=k)
        
        # 4. 创建多项式特征
        if create_polynomial and X_processed.shape[1] <= 15:
            X_processed = self.create_polynomial_features(X_processed)
        
        # 5. 创建分箱特征
        if create_binning:
            X_processed = self.create_binned_features(X_processed)
        
        # 6. 嵌入法特征选择
        if use_embedded:
            X_processed = self.embedded_feature_selection(X_processed, y)
        
        # 7. 多重共线性检测
        if check_vif:
            X_processed = self.check_multicollinearity(X_processed)
        
        print("\n" + "=" * 60)
        print(f"特征工程完成!")
        print(f"原始特征数: {X.shape[1]}")
        print(f"最终特征数: {X_processed.shape[1]}")
        print(f"特征变化: {X_processed.shape[1] - X.shape[1]:+d}")
        print("=" * 60)
        
        # 保存最终特征信息
        self.selected_features = X_processed.columns.tolist()
        
        return X_processed
    
    def get_feature_importance_summary(self):
        """获取特征重要性总结"""
        return self.feature_importance_scores
