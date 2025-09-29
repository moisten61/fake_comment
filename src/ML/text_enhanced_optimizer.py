#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文本增强优化器 - 结合评论文本和特征的深度学习方案
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 文本处理
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# 尝试导入高级库
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("注意: transformers未安装，将使用TF-IDF替代")

class TextEnhancedOptimizer:
    """文本增强优化器"""
    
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
        
    def load_and_process_data(self, file_path):
        """加载数据并提取文本特征"""
        print("=" * 60)
        print("文本增强优化器 - 结合评论文本和特征")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"数据形状: {self.data.shape}")
        
        # 检查是否有评论文本
        if 'comment_text' not in self.data.columns:
            print("❌ 数据中没有comment_text列，无法进行文本分析")
            return None, None, None
        
        print(f"✅ 发现评论文本列，样本数: {len(self.data)}")
        
        # 提取数据
        texts = self.data['comment_text'].fillna('').astype(str)
        y = self.data['is_fake'].copy()
        
        # 提取原有特征
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        X_features = self.data[available_features].copy()
        
        # 清理特征数据
        X_features = X_features.replace(-1, 0).fillna(0)
        for col in X_features.columns:
            X_features[col] = (X_features[col] > 0.5).astype(int)
        
        print(f"可用特征数: {len(available_features)}")
        print(f"文本样本示例: {texts.iloc[0][:100]}...")
        
        return texts, X_features, y
    
    def extract_text_features(self, texts):
        """提取文本特征"""
        print("\n步骤 1: 提取文本特征")
        print("-" * 40)
        
        if TRANSFORMERS_AVAILABLE:
            return self.extract_bert_features(texts)
        else:
            return self.extract_tfidf_features(texts)
    
    def extract_tfidf_features(self, texts):
        """使用TF-IDF提取文本特征"""
        print("使用TF-IDF提取文本特征...")
        
        # 创建TF-IDF向量化器
        vectorizer = TfidfVectorizer(
            max_features=300,  # 限制特征数量
            stop_words='english',
            ngram_range=(1, 2),  # 1-2 gram
            min_df=2,
            max_df=0.95
        )
        
        # 转换文本
        X_text = vectorizer.fit_transform(texts)
        X_text_df = pd.DataFrame(
            X_text.toarray(), 
            columns=[f'tfidf_{i}' for i in range(X_text.shape[1])]
        )
        
        print(f"TF-IDF特征维度: {X_text_df.shape[1]}")
        return X_text_df
    
    def extract_bert_features(self, texts):
        """使用BERT提取文本特征"""
        print("使用BERT提取文本特征...")
        
        try:
            # 加载预训练模型
            model_name = "distilbert-base-uncased"  # 使用轻量级BERT
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            
            # 批量处理文本
            embeddings = []
            batch_size = 16
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size].tolist()
                
                # 标记化
                inputs = tokenizer(
                    batch_texts, 
                    padding=True, 
                    truncation=True, 
                    max_length=128,
                    return_tensors='pt'
                )
                
                # 获取嵌入
                with torch.no_grad():
                    outputs = model(**inputs)
                    # 使用CLS token的嵌入
                    batch_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
                    embeddings.append(batch_embeddings)
                
                if i % 50 == 0:
                    print(f"处理进度: {i}/{len(texts)}")
            
            # 合并所有嵌入
            all_embeddings = np.vstack(embeddings)
            
            # 降维到合理大小
            from sklearn.decomposition import PCA
            pca = PCA(n_components=100)
            embeddings_reduced = pca.fit_transform(all_embeddings)
            
            X_text_df = pd.DataFrame(
                embeddings_reduced,
                columns=[f'bert_{i}' for i in range(embeddings_reduced.shape[1])]
            )
            
            print(f"BERT特征维度: {X_text_df.shape[1]}")
            print(f"方差解释比例: {pca.explained_variance_ratio_.sum():.3f}")
            
            return X_text_df
            
        except Exception as e:
            print(f"BERT特征提取失败: {e}")
            print("回退到TF-IDF方法")
            return self.extract_tfidf_features(texts)
    
    def combine_features(self, X_text, X_features):
        """合并文本特征和原有特征"""
        print("\n步骤 2: 合并特征")
        print("-" * 40)
        
        # 确保索引对齐
        X_text.index = X_features.index
        
        # 合并特征
        X_combined = pd.concat([X_features, X_text], axis=1)
        
        print(f"原有特征: {X_features.shape[1]}")
        print(f"文本特征: {X_text.shape[1]}")
        print(f"合并后特征: {X_combined.shape[1]}")
        
        return X_combined
    
    def advanced_feature_engineering(self, X_combined, y):
        """高级特征工程"""
        print("\n步骤 3: 高级特征工程")
        print("-" * 40)
        
        X_enhanced = X_combined.copy()
        
        # 1. 原有特征的组合
        feature_cols = [col for col in X_combined.columns if col.startswith(('if_', 'auth', 'fake'))]
        if len(feature_cols) > 0:
            # 真实性特征
            authentic_cols = [col for col in feature_cols if any(x in col for x in ['story', 'process', 'personal', 'friend', 'both_sides', 'hesitant', 'details', 'subjective'])]
            if authentic_cols:
                X_enhanced['authentic_combo'] = X_enhanced[authentic_cols].sum(axis=1)
            
            # 虚假性特征
            fake_cols = [col for col in feature_cols if any(x in col for x in ['structured', 'logical', 'emotional', 'brief', 'promote', 'positive', 'persuasive'])]
            if fake_cols:
                X_enhanced['fake_combo'] = X_enhanced[fake_cols].sum(axis=1)
        
        # 2. 文本特征的统计
        text_cols = [col for col in X_combined.columns if col.startswith(('tfidf_', 'bert_'))]
        if len(text_cols) > 0:
            X_enhanced['text_feature_sum'] = X_enhanced[text_cols].sum(axis=1)
            X_enhanced['text_feature_mean'] = X_enhanced[text_cols].mean(axis=1)
            X_enhanced['text_feature_std'] = X_enhanced[text_cols].std(axis=1)
            X_enhanced['text_feature_max'] = X_enhanced[text_cols].max(axis=1)
        
        # 3. 交互特征（文本×原有特征）
        if 'authentic_combo' in X_enhanced.columns and 'text_feature_sum' in X_enhanced.columns:
            X_enhanced['auth_text_interaction'] = X_enhanced['authentic_combo'] * X_enhanced['text_feature_sum']
        
        if 'fake_combo' in X_enhanced.columns and 'text_feature_sum' in X_enhanced.columns:
            X_enhanced['fake_text_interaction'] = X_enhanced['fake_combo'] * X_enhanced['text_feature_sum']
        
        print(f"特征工程完成: {X_combined.shape[1]} -> {X_enhanced.shape[1]}")
        return X_enhanced
    
    def train_and_evaluate_models(self, X, y):
        """训练和评估多种模型"""
        print("\n步骤 4: 训练和评估模型")
        print("-" * 40)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        models = {
            '逻辑回归': LogisticRegression(C=10, max_iter=1000, random_state=42),
            '随机森林': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
            '梯度提升': GradientBoostingClassifier(n_estimators=200, max_depth=8, random_state=42),
        }
        
        # 尝试导入XGBoost
        try:
            from xgboost import XGBClassifier
            models['XGBoost'] = XGBClassifier(n_estimators=200, max_depth=8, random_state=42)
        except ImportError:
            pass
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            try:
                # 训练
                if name == '逻辑回归':
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # 评估
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                results[name] = {
                    'accuracy': accuracy,
                    'f1_score': f1,
                    'precision': precision,
                    'recall': recall,
                    'auc': auc
                }
                
                # 检查是否达标
                target_met = accuracy >= self.target_accuracy and f1 >= self.target_f1
                status = "✅ 达标" if target_met else "❌ 未达标"
                
                print(f"  准确率: {accuracy:.4f} | F1: {f1:.4f} | {status}")
                
            except Exception as e:
                print(f"  {name} 训练失败: {e}")
        
        return results
    
    def run_text_enhanced_optimization(self, file_path):
        """运行文本增强优化"""
        print("🚀 文本增强优化器")
        print("🎯 策略：评论文本 + 人工特征")
        
        try:
            # 1. 加载数据
            texts, X_features, y = self.load_and_process_data(file_path)
            if texts is None:
                return None
            
            # 2. 提取文本特征
            X_text = self.extract_text_features(texts)
            
            # 3. 合并特征
            X_combined = self.combine_features(X_text, X_features)
            
            # 4. 特征工程
            X_enhanced = self.advanced_feature_engineering(X_combined, y)
            
            # 5. 训练评估
            results = self.train_and_evaluate_models(X_enhanced, y)
            
            # 6. 总结
            print("\n" + "=" * 60)
            print("🏁 文本增强优化结果:")
            print("=" * 60)
            
            if results:
                best_model = max(results.items(), key=lambda x: (x[1]['accuracy'] + x[1]['f1_score']) / 2)
                print(f"最佳模型: {best_model[0]}")
                print(f"准确率: {best_model[1]['accuracy']:.4f}")
                print(f"F1分数: {best_model[1]['f1_score']:.4f}")
                
                if (best_model[1]['accuracy'] >= self.target_accuracy and 
                    best_model[1]['f1_score'] >= self.target_f1):
                    print("🎉 达到90%目标！")
                    return True
                else:
                    print("❌ 未达到90%目标")
                    return False
            
        except Exception as e:
            print(f"❌ 文本增强优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    file_path = input("请输入数据文件路径: ").strip()
    optimizer = TextEnhancedOptimizer()
    return optimizer.run_text_enhanced_optimization(file_path)


if __name__ == "__main__":
    main()
