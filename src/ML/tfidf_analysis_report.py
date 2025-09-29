#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TF-IDF特征分析报告 - 解析为什么TF-IDF在虚假评论检测中效果出色
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns

class TFIDFAnalysisReport:
    """TF-IDF分析报告生成器"""
    
    def __init__(self):
        self.vectorizer = None
        self.model = None
        
    def analyze_tfidf_effectiveness(self, file_path):
        """分析TF-IDF的有效性"""
        print("=" * 60)
        print("TF-IDF在虚假评论检测中的原理分析")
        print("=" * 60)
        
        # 加载数据
        data = pd.read_csv(file_path)
        texts = data['comment_text'].fillna('').astype(str)
        y = data['is_fake']
        
        print(f"数据总数: {len(texts)}")
        print(f"真实评论: {(y==0).sum()}, 虚假评论: {(y==1).sum()}")
        
        # 创建TF-IDF向量化器
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            stop_words='english'
        )
        
        # 训练TF-IDF
        X_tfidf = self.vectorizer.fit_transform(texts)
        
        # 训练逻辑回归模型
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.model = LogisticRegression(C=1, max_iter=1000)
        self.model.fit(X_train, y_train)
        
        # 分析结果
        self.analyze_discriminative_features()
        self.analyze_text_patterns(texts, y)
        self.explain_effectiveness()
        
    def analyze_discriminative_features(self):
        """分析判别性特征"""
        print("\n" + "="*50)
        print("🔍 最具判别力的TF-IDF特征分析")
        print("="*50)
        
        # 获取特征名称和权重
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.model.coef_[0]
        
        # 创建特征重要性DataFrame
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        }).sort_values('abs_coefficient', ascending=False)
        
        print("Top 20 最具判别力的特征:")
        print("-" * 50)
        
        for i, (_, row) in enumerate(feature_importance.head(20).iterrows(), 1):
            coef = row['coefficient']
            direction = "→虚假" if coef > 0 else "→真实"
            print(f"{i:2d}. {row['feature']:<20} {coef:+.4f} {direction}")
        
        # 分析虚假评论的特征词
        print(f"\n🔴 强烈指向虚假评论的特征 (系数 > 0.5):")
        fake_features = feature_importance[feature_importance['coefficient'] > 0.5]['feature'].tolist()
        print(f"   {fake_features[:10]}")
        
        # 分析真实评论的特征词
        print(f"\n🟢 强烈指向真实评论的特征 (系数 < -0.5):")
        real_features = feature_importance[feature_importance['coefficient'] < -0.5]['feature'].tolist()
        print(f"   {real_features[:10]}")
        
        return feature_importance
    
    def analyze_text_patterns(self, texts, y):
        """分析文本模式"""
        print(f"\n" + "="*50)
        print("📊 真实 vs 虚假评论的文本模式对比")
        print("="*50)
        
        real_texts = texts[y == 0]
        fake_texts = texts[y == 1]
        
        # 文本长度分析
        real_lengths = real_texts.str.len()
        fake_lengths = fake_texts.str.len()
        
        print(f"📏 文本长度统计:")
        print(f"   真实评论平均长度: {real_lengths.mean():.1f} 字符")
        print(f"   虚假评论平均长度: {fake_lengths.mean():.1f} 字符")
        print(f"   长度差异: {fake_lengths.mean() - real_lengths.mean():+.1f} 字符")
        
        # 词汇多样性分析
        real_word_counts = real_texts.str.split().str.len()
        fake_word_counts = fake_texts.str.split().str.len()
        
        print(f"\n📝 词汇统计:")
        print(f"   真实评论平均词数: {real_word_counts.mean():.1f}")
        print(f"   虚假评论平均词数: {fake_word_counts.mean():.1f}")
        
        # 常见词汇分析
        self.analyze_common_words(real_texts, fake_texts)
        
    def analyze_common_words(self, real_texts, fake_texts):
        """分析常见词汇差异"""
        print(f"\n🔤 高频词汇分析:")
        
        # 简单的词频统计
        def get_word_freq(texts, top_n=10):
            all_words = ' '.join(texts).lower().split()
            # 简单过滤停用词
            stop_words = {'the', 'and', 'was', 'is', 'in', 'to', 'of', 'a', 'for', 'with', 'it', 'this', 'that', 'we', 'were', 'had', 'have', 'very', 'our'}
            filtered_words = [word for word in all_words if word not in stop_words and len(word) > 2]
            
            word_freq = {}
            for word in filtered_words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            return sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        real_top_words = get_word_freq(real_texts)
        fake_top_words = get_word_freq(fake_texts)
        
        print("   真实评论高频词:")
        for word, freq in real_top_words:
            print(f"     {word}: {freq}")
            
        print("   虚假评论高频词:")
        for word, freq in fake_top_words:
            print(f"     {word}: {freq}")
    
    def explain_effectiveness(self):
        """解释TF-IDF有效性的原理"""
        print(f"\n" + "="*60)
        print("💡 TF-IDF在虚假评论检测中有效的原理解析")
        print("="*60)
        
        explanations = [
            "🎯 **词汇选择差异捕捉**",
            "   • 虚假评论倾向使用通用的积极词汇（excellent, amazing, perfect）",
            "   • 真实评论包含更多具体的细节词汇（room, bathroom, staff, breakfast）",
            "   • TF-IDF能够识别这些词汇使用模式的差异",
            "",
            "📊 **频率逆向加权机制**",
            "   • 常见词（如'good', 'nice'）权重较低，因为在所有评论中都很常见",
            "   • 特定领域词汇（如'concierge', 'amenities'）权重较高",
            "   • 虚假评论的营销词汇模式被有效识别",
            "",
            "🔗 **N-gram特征的威力**",
            "   • 单词组合（如'highly recommend', 'outstanding service'）更具判别力",
            "   • 虚假评论中的固定搭配模式容易被识别",
            "   • 真实评论的自然语言变化更丰富",
            "",
            "⚖️ **统计学习的优势**",
            "   • TF-IDF提供数值化的文本表示，适合机器学习算法",
            "   • 逻辑回归能够学习词汇组合的线性判别边界",
            "   • 高维稀疏特征空间中的模式识别",
            "",
            "🎨 **语言风格差异**",
            "   • 虚假评论语言更加正式、营销化",
            "   • 真实评论包含更多个人化表达和细节描述",
            "   • TF-IDF能够量化这些文体差异"
        ]
        
        for explanation in explanations:
            print(explanation)
        
        print(f"\n🚀 **为什么TF-IDF + 数值特征效果更好？**")
        print("   • TF-IDF捕捉语言内容特征")
        print("   • 22个数值特征捕捉语言结构特征")
        print("   • 两者结合实现内容+结构的全面分析")
        print("   • 多模态特征融合提升判别能力")
        
    def generate_recommendations(self):
        """生成使用建议"""
        print(f"\n" + "="*60)
        print("📋 TF-IDF优化建议")
        print("="*60)
        
        recommendations = [
            "1. **特征工程优化**",
            "   • 调整max_features参数（1000-3000之间效果最佳）",
            "   • 使用n-gram（1,2）或（1,3）捕捉词汇组合",
            "   • 适当的min_df和max_df过滤噪声",
            "",
            "2. **文本预处理**",
            "   • 保留标点符号（感叹号、问号有判别价值）",
            "   • 考虑词性标注（形容词、副词更具判别力）",
            "   • 处理同义词和词形变化",
            "",
            "3. **模型选择**",
            "   • 逻辑回归：简单有效，可解释性强",
            "   • 随机森林：处理特征交互，减少过拟合",
            "   • SVM：在高维稀疏空间表现优秀",
            "",
            "4. **特征组合策略**",
            "   • TF-IDF + 手工特征：最佳性能组合",
            "   • 考虑情感分析特征",
            "   • 添加文本统计特征（长度、词汇多样性等）"
        ]
        
        for rec in recommendations:
            print(rec)

def main():
    """主函数"""
    import os
    
    # 切换到正确目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    file_path = "feature_analysis_results_100x2_gpt-5-chat.csv"
    
    if not os.path.exists(file_path):
        print(f"❌ 找不到数据文件: {file_path}")
        return
    
    analyzer = TFIDFAnalysisReport()
    analyzer.analyze_tfidf_effectiveness(file_path)
    analyzer.generate_recommendations()

if __name__ == "__main__":
    main()
