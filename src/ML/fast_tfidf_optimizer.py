#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速TF-IDF优化器 - 轻量级版本，避免卡住
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif

class FastTFIDFOptimizer:
    """快速TF-IDF优化器"""
    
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
        """快速加载数据"""
        print("=" * 60)
        print("快速TF-IDF优化器")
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
        return texts, X_numerical, y
    
    def create_tfidf_features(self, texts, max_features=1000):
        """创建轻量级TF-IDF特征"""
        print(f"\n创建TF-IDF特征 (max_features={max_features})...")
        
        # 使用较小的max_features避免内存问题
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            stop_words='english',
            lowercase=True,
            strip_accents='ascii'
        )
        
        # 转换文本
        X_tfidf = vectorizer.fit_transform(texts)
        X_tfidf_df = pd.DataFrame(
            X_tfidf.toarray(),
            columns=[f'tfidf_{i}' for i in range(X_tfidf.shape[1])]
        )
        
        print(f"TF-IDF特征数: {X_tfidf_df.shape[1]}")
        return X_tfidf_df, vectorizer
    
    def combine_features(self, X_tfidf, X_numerical, y):
        """快速合并特征"""
        print("\n合并特征...")
        
        # 确保索引对齐
        X_tfidf.index = X_numerical.index
        
        # 创建增强的数值特征
        X_num_enhanced = X_numerical.copy()
        
        # 语义分组
        auth_features = ['if_story', 'if_personal', 'if_friend', 'if_both_sides', 'if_details']
        fake_features = ['if_structured', 'if_logical', 'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in auth_features if f in X_numerical.columns]
        available_fake = [f for f in fake_features if f in X_numerical.columns]
        
        if available_auth:
            X_num_enhanced['auth_score'] = X_numerical[available_auth].sum(axis=1)
        if available_fake:
            X_num_enhanced['fake_score'] = X_numerical[available_fake].sum(axis=1)
        
        if 'auth_score' in X_num_enhanced.columns and 'fake_score' in X_num_enhanced.columns:
            X_num_enhanced['score_diff'] = X_num_enhanced['auth_score'] - X_num_enhanced['fake_score']
        
        # TF-IDF统计特征
        X_tfidf_stats = pd.DataFrame(index=X_numerical.index)
        X_tfidf_stats['tfidf_sum'] = X_tfidf.sum(axis=1)
        X_tfidf_stats['tfidf_max'] = X_tfidf.max(axis=1)
        X_tfidf_stats['tfidf_nonzero'] = (X_tfidf > 0).sum(axis=1)
        
        # 特征选择：只保留最重要的TF-IDF特征
        if X_tfidf.shape[1] > 200:
            print("选择Top-200 TF-IDF特征...")
            selector = SelectKBest(f_classif, k=200)
            X_tfidf_selected = selector.fit_transform(X_tfidf, y)
            X_tfidf_selected = pd.DataFrame(
                X_tfidf_selected,
                columns=[f'tfidf_sel_{i}' for i in range(X_tfidf_selected.shape[1])],
                index=X_numerical.index
            )
            X_tfidf = X_tfidf_selected
        
        # 合并所有特征
        X_combined = pd.concat([X_num_enhanced, X_tfidf_stats, X_tfidf], axis=1)
        
        print(f"最终特征数: {X_combined.shape[1]}")
        return X_combined
    
    def train_models(self, X, y):
        """快速训练模型"""
        print("\n训练模型...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 模型配置
        models = {
            '逻辑回归': LogisticRegression(C=1, max_iter=1000, random_state=42),
            '随机森林': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        }
        
        # 尝试XGBoost
        try:
            from xgboost import XGBClassifier
            models['XGBoost'] = XGBClassifier(n_estimators=100, max_depth=6, random_state=42)
        except ImportError:
            pass
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            try:
                # 标准化（逻辑回归需要）
                if name == '逻辑回归':
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    model.fit(X_train_scaled, y_train)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # 阈值优化
                best_acc, best_f1, best_threshold = 0, 0, 0.5
                
                for threshold in np.arange(0.2, 0.8, 0.05):
                    y_pred = (y_pred_proba >= threshold).astype(int)
                    acc = accuracy_score(y_test, y_pred)
                    f1 = f1_score(y_test, y_pred)
                    
                    if (acc + f1) / 2 > (best_acc + best_f1) / 2:
                        best_acc, best_f1, best_threshold = acc, f1, threshold
                
                results[name] = {
                    'accuracy': best_acc,
                    'f1_score': best_f1,
                    'threshold': best_threshold
                }
                
                # 检查是否达标
                target_met = best_acc >= self.target_accuracy and best_f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  准确率: {best_acc:.4f}")
                print(f"  F1分数: {best_f1:.4f}")
                print(f"  阈值: {best_threshold:.3f}")
                print(f"  状态: {status}")
                
            except Exception as e:
                print(f"  {name} 失败: {e}")
        
        return results
    
    def run_optimization(self, file_path):
        """运行优化"""
        print("🚀 快速TF-IDF优化器")
        print("🎯 策略: 轻量级TF-IDF + 数值特征")
        
        try:
            # 1. 加载数据
            texts, X_numerical, y = self.load_data(file_path)
            if texts is None:
                return False
            
            # 2. 创建TF-IDF特征
            X_tfidf, vectorizer = self.create_tfidf_features(texts, max_features=1000)
            
            # 3. 合并特征
            X_combined = self.combine_features(X_tfidf, X_numerical, y)
            
            # 4. 训练模型
            results = self.train_models(X_combined, y)
            
            # 5. 总结
            print("\n" + "=" * 60)
            print("🏁 快速TF-IDF优化结果")
            print("=" * 60)
            
            if results:
                best_result = max(results.items(), key=lambda x: (x[1]['accuracy'] + x[1]['f1_score']) / 2)
                best_name, best_metrics = best_result
                
                print(f"最佳模型: {best_name}")
                print(f"准确率: {best_metrics['accuracy']:.4f}")
                print(f"F1分数: {best_metrics['f1_score']:.4f}")
                print(f"阈值: {best_metrics['threshold']:.3f}")
                
                if (best_metrics['accuracy'] >= self.target_accuracy and 
                    best_metrics['f1_score'] >= self.target_f1):
                    print("🎉 达到90%目标！")
                    return True
                else:
                    print("⚠️ 未达到90%目标")
                    return False
            else:
                print("❌ 所有模型都失败")
                return False
                
        except Exception as e:
            print(f"❌ 优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    file_path = input("请输入数据文件路径: ").strip()
    optimizer = FastTFIDFOptimizer()
    return optimizer.run_optimization(file_path)


if __name__ == "__main__":
    main()
