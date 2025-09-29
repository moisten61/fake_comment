#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征分析报告生成脚本
分析真假评论各参数的区分度和统计差异
"""

import os
import csv
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple


class FeatureReportGenerator:
    """特征分析报告生成器"""
    
    def __init__(self):
        self.feature_columns = [
            "if_story", "if_process", "if_recommend_natural", "if_oral", "if_natural",
            "if_short_long", "if_personal", "if_friend", "if_both_sides", "if_hesitant",
            "if_details", "if_grammar_error", "if_subjective", "if_logical_jump",
            "if_structured", "if_logical", "if_emotional", "if_brief", "if_promote",
            "if_too_positive", "if_parallel_short", "if_persuasive"
        ]
        
        # 特征描述映射
        self.feature_descriptions = {
            "if_story": "是否运用故事化描述",
            "if_process": "是否注重体验过程",
            "if_recommend_natural": "推荐意见融入是否自然",
            "if_oral": "是否口语化",
            "if_natural": "语言是否灵活",
            "if_short_long": "是否长短句交错",
            "if_personal": "是否注重个人感受",
            "if_friend": "是否更像'分享经历的朋友'",
            "if_both_sides": "是否同时涉及优缺点",
            "if_hesitant": "是否带有犹豫不决的态度",
            "if_details": "是否包含具体细节",
            "if_grammar_error": "是否有语法错误",
            "if_subjective": "是否有主观色彩",
            "if_logical_jump": "是否有逻辑跳跃",
            "if_structured": "语言是否结构工整",
            "if_logical": "是否逻辑清晰",
            "if_emotional": "情感是否强烈",
            "if_brief": "表达是否简明",
            "if_promote": "是否带有劝诱推广意图",
            "if_too_positive": "是否过于正面",
            "if_parallel_short": "是否使用并列短句",
            "if_persuasive": "是否有劝说语气"
        }
    
    def load_data(self, csv_path: str) -> pd.DataFrame:
        """加载CSV数据"""
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
            print(f"成功加载数据，共 {len(df)} 条记录")
            
            # 过滤成功分析的记录
            df_success = df[df['analysis_status'] == '成功'].copy()
            print(f"成功分析的记录: {len(df_success)} 条")
            
            return df_success
        except Exception as e:
            print(f"加载数据失败: {e}")
            return pd.DataFrame()
    
    def calculate_feature_statistics(self, df: pd.DataFrame) -> Dict:
        """计算特征统计信息"""
        stats = {}
        
        # 分离真假评论
        real_comments = df[df['is_fake'] == 0]
        fake_comments = df[df['is_fake'] == 1]
        
        print(f"真实评论: {len(real_comments)} 条")
        print(f"虚假评论: {len(fake_comments)} 条")
        
        for feature in self.feature_columns:
            # 转换为数值类型
            real_values = pd.to_numeric(real_comments[feature], errors='coerce').fillna(0)
            fake_values = pd.to_numeric(fake_comments[feature], errors='coerce').fillna(0)
            
            # 计算均值
            real_mean = real_values.mean()
            fake_mean = fake_values.mean()
            
            # 计算差值（真实评论均值 - 虚假评论均值）
            difference = real_mean - fake_mean
            
            # 计算区分度（绝对差值）
            discrimination = abs(difference)
            
            # 计算标准差
            real_std = real_values.std()
            fake_std = fake_values.std()
            
            # 统计各值的分布
            real_dist = real_values.value_counts().sort_index()
            fake_dist = fake_values.value_counts().sort_index()
            
            stats[feature] = {
                'description': self.feature_descriptions[feature],
                'real_mean': real_mean,
                'fake_mean': fake_mean,
                'difference': difference,
                'discrimination': discrimination,
                'real_std': real_std,
                'fake_std': fake_std,
                'real_distribution': real_dist.to_dict(),
                'fake_distribution': fake_dist.to_dict(),
                'real_count': len(real_comments),
                'fake_count': len(fake_comments)
            }
        
        return stats
    
    def rank_features_by_discrimination(self, stats: Dict) -> List[Tuple[str, float]]:
        """按区分度排序特征"""
        feature_discrimination = []
        for feature, stat in stats.items():
            feature_discrimination.append((feature, stat['discrimination']))
        
        # 按区分度降序排序
        feature_discrimination.sort(key=lambda x: x[1], reverse=True)
        return feature_discrimination
    
    def generate_markdown_report(self, stats: Dict, csv_path: str) -> str:
        """生成Markdown报告"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        csv_filename = Path(csv_path).name
        
        # 按区分度排序特征
        ranked_features = self.rank_features_by_discrimination(stats)
        
        # 计算总体统计
        total_real = list(stats.values())[0]['real_count']
        total_fake = list(stats.values())[0]['fake_count']
        
        md_content = f"""# 特征分析报告

## 基本信息

- **分析时间**: {timestamp}
- **数据源**: {csv_filename}
- **真实评论数量**: {total_real} 条
- **虚假评论数量**: {total_fake} 条
- **分析特征数量**: {len(self.feature_columns)} 个

---

## 特征区分度排名

按照真假评论之间的差异程度排序（区分度 = |真实评论均值 - 虚假评论均值|）：

| 排名 | 特征名称 | 特征描述 | 区分度 | 真实评论均值 | 虚假评论均值 | 差值 |
|------|----------|----------|--------|--------------|--------------|------|
"""
        
        for i, (feature, discrimination) in enumerate(ranked_features, 1):
            stat = stats[feature]
            md_content += f"| {i} | `{feature}` | {stat['description']} | {discrimination:.3f} | {stat['real_mean']:.3f} | {stat['fake_mean']:.3f} | {stat['difference']:+.3f} |\n"
        
        md_content += f"""

---

## 详细特征分析

"""
        
        # 分类显示特征
        high_discrimination = [f for f, d in ranked_features if d >= 0.3]
        medium_discrimination = [f for f, d in ranked_features if 0.1 <= d < 0.3]
        low_discrimination = [f for f, d in ranked_features if d < 0.1]
        
        md_content += f"""### 高区分度特征 (≥0.3)

共 {len(high_discrimination)} 个特征，这些特征在区分真假评论方面表现突出：

"""
        
        for feature in high_discrimination:
            stat = stats[feature]
            tendency = "真实评论倾向" if stat['difference'] > 0 else "虚假评论倾向"
            md_content += f"""#### {stat['description']} (`{feature}`)

- **区分度**: {stat['discrimination']:.3f}
- **差值**: {stat['difference']:+.3f} ({tendency})
- **真实评论**: 均值 {stat['real_mean']:.3f}, 标准差 {stat['real_std']:.3f}
- **虚假评论**: 均值 {stat['fake_mean']:.3f}, 标准差 {stat['fake_std']:.3f}
- **分布情况**:
  - 真实评论: {dict(stat['real_distribution'])}
  - 虚假评论: {dict(stat['fake_distribution'])}

"""
        
        md_content += f"""### 中等区分度特征 (0.1-0.3)

共 {len(medium_discrimination)} 个特征，这些特征有一定的区分能力：

"""
        
        for feature in medium_discrimination:
            stat = stats[feature]
            tendency = "真实评论倾向" if stat['difference'] > 0 else "虚假评论倾向"
            md_content += f"""#### {stat['description']} (`{feature}`)

- **区分度**: {stat['discrimination']:.3f}
- **差值**: {stat['difference']:+.3f} ({tendency})
- **真实评论均值**: {stat['real_mean']:.3f}
- **虚假评论均值**: {stat['fake_mean']:.3f}

"""
        
        md_content += f"""### 低区分度特征 (<0.1)

共 {len(low_discrimination)} 个特征，这些特征在区分真假评论方面作用较小：

"""
        
        for feature in low_discrimination:
            stat = stats[feature]
            md_content += f"- **{stat['description']}** (`{feature}`): 区分度 {stat['discrimination']:.3f}\n"
        
        md_content += f"""

---

## 特征类型分析

### 真实评论特征倾向

以下特征在真实评论中更常见（差值 > 0）：

"""
        
        real_tendencies = [(f, stats[f]) for f in self.feature_columns if stats[f]['difference'] > 0]
        real_tendencies.sort(key=lambda x: x[1]['difference'], reverse=True)
        
        for feature, stat in real_tendencies:
            md_content += f"- **{stat['description']}**: +{stat['difference']:.3f}\n"
        
        md_content += f"""

### 虚假评论特征倾向

以下特征在虚假评论中更常见（差值 < 0）：

"""
        
        fake_tendencies = [(f, stats[f]) for f in self.feature_columns if stats[f]['difference'] < 0]
        fake_tendencies.sort(key=lambda x: x[1]['difference'])
        
        for feature, stat in fake_tendencies:
            md_content += f"- **{stat['description']}**: {stat['difference']:.3f}\n"
        
        md_content += f"""

---

## 统计总结

### 关键发现

1. **最具区分度的特征**: {ranked_features[0][0]} (区分度: {ranked_features[0][1]:.3f})
2. **最不具区分度的特征**: {ranked_features[-1][0]} (区分度: {ranked_features[-1][1]:.3f})
3. **高区分度特征数量**: {len(high_discrimination)} 个
4. **真实评论倾向特征**: {len(real_tendencies)} 个
5. **虚假评论倾向特征**: {len(fake_tendencies)} 个

### 分析说明

- **区分度**: 表示该特征在区分真假评论方面的能力，值越大区分能力越强
- **差值**: 真实评论均值减去虚假评论均值，正值表示真实评论倾向，负值表示虚假评论倾向
- **均值**: 该特征在对应类型评论中的平均出现率（0-1之间）
- **标准差**: 表示数据的离散程度

### 建议

1. 重点关注高区分度特征进行模型训练
2. 结合多个中等区分度特征可能获得更好的分类效果
3. 低区分度特征可以考虑在特征选择时剔除
4. 注意特征的实际语言学意义，避免过拟合
"""
        
        return md_content
    
    def save_report(self, md_content: str, csv_path: str):
        """保存报告"""
        csv_filename = Path(csv_path).stem
        output_filename = f"feature_analysis_report_{csv_filename}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        output_path = Path(csv_path).parent / output_filename
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(md_content)
            print(f"报告已保存到: {output_path}")
        except Exception as e:
            print(f"保存报告失败: {e}")
    
    def generate_report(self, csv_path: str):
        """生成完整报告"""
        print("=" * 60)
        print("特征分析报告生成工具")
        print("=" * 60)
        
        # 加载数据
        df = self.load_data(csv_path)
        if df.empty:
            print("无法加载数据，程序退出")
            return
        
        # 计算统计信息
        print("正在计算特征统计信息...")
        stats = self.calculate_feature_statistics(df)
        
        # 生成报告
        print("正在生成分析报告...")
        md_content = self.generate_markdown_report(stats, csv_path)
        
        # 保存报告
        self.save_report(md_content, csv_path)
        
        # 显示简要统计
        ranked_features = self.rank_features_by_discrimination(stats)
        print("\n" + "=" * 60)
        print("报告生成完成!")
        print(f"最具区分度的前5个特征:")
        for i, (feature, discrimination) in enumerate(ranked_features[:5], 1):
            desc = stats[feature]['description']
            print(f"  {i}. {desc} (区分度: {discrimination:.3f})")
        print("=" * 60)


    def generate_multi_model_report(self, csv_files: List[str]):
        """生成多模型对比报告"""
        print("=" * 60)
        print("多模型特征分析对比报告生成工具")
        print("=" * 60)
        
        # 加载整合的多模型数据
        if len(csv_files) != 1:
            print("错误: 多模型模式应该只有一个整合的CSV文件")
            return
            
        csv_path = csv_files[0]
        if not os.path.exists(csv_path):
            print(f"文件不存在: {csv_path}")
            return
            
        df = self.load_data(csv_path)
        if df.empty:
            print("无法加载数据")
            return
        
        # 检查是否有model_used列
        if 'model_used' not in df.columns:
            print("错误: CSV文件中缺少model_used列")
            return
        
        # 按模型分组数据
        all_data = {}
        all_stats = {}
        
        models = df['model_used'].unique()
        print(f"发现 {len(models)} 个模型: {', '.join(models)}")
        
        for model in models:
            model_df = df[df['model_used'] == model].copy()
            all_data[model] = model_df
            all_stats[model] = self.calculate_feature_statistics(model_df)
            print(f"已处理模型 {model} 的数据: {len(model_df)} 条记录")
        
        if not all_data:
            print("没有有效的数据")
            return
        
        # 生成对比报告
        md_content = self.generate_multi_model_markdown_report(all_stats, csv_files)
        
        # 保存报告
        output_filename = f"multi_model_comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        output_path = Path(csv_path).parent / output_filename
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(md_content)
            print(f"多模型对比报告已保存到: {output_path}")
        except Exception as e:
            print(f"保存报告失败: {e}")
    
    def generate_multi_model_markdown_report(self, all_stats: Dict, csv_files: List[str]) -> str:
        """生成多模型对比Markdown报告"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        models = list(all_stats.keys())
        
        md_content = f"""# 多模型特征分析对比报告

## 基本信息

- **分析时间**: {timestamp}
- **对比模型数量**: {len(models)} 个
- **模型列表**: {', '.join(models)}
- **分析特征数量**: {len(self.feature_columns)} 个

---

## 模型整体表现对比

| 模型名称 | 真实评论数 | 虚假评论数 | 总评论数 |
|----------|------------|------------|----------|
"""
        
        for model in models:
            stats = all_stats[model]
            first_feature_stats = list(stats.values())[0]
            real_count = first_feature_stats['real_count']
            fake_count = first_feature_stats['fake_count']
            total_count = real_count + fake_count
            md_content += f"| {model} | {real_count} | {fake_count} | {total_count} |\n"
        
        md_content += f"""

---

## 特征区分度对比

按特征显示各模型的区分度：

| 特征名称 | 特征描述 |"""
        
        # 添加模型列标题
        for model in models:
            md_content += f" {model} |"
        md_content += "\n|----------|----------|"
        for _ in models:
            md_content += "----------|"
        md_content += "\n"
        
        # 为每个特征添加行
        for feature in self.feature_columns:
            desc = self.feature_descriptions[feature]
            md_content += f"| `{feature}` | {desc} |"
            
            for model in models:
                discrimination = all_stats[model][feature]['discrimination']
                md_content += f" {discrimination:.3f} |"
            md_content += "\n"
        
        md_content += f"""

---

## 各模型最佳区分特征

"""
        
        for model in models:
            stats = all_stats[model]
            ranked_features = self.rank_features_by_discrimination(stats)
            top_5 = ranked_features[:5]
            
            md_content += f"""### {model} 模型

**前5个最具区分度的特征**:

| 排名 | 特征 | 区分度 | 真实评论均值 | 虚假评论均值 | 差值 |
|------|------|--------|--------------|--------------|------|
"""
            
            for i, (feature, discrimination) in enumerate(top_5, 1):
                stat = stats[feature]
                md_content += f"| {i} | {self.feature_descriptions[feature]} | {discrimination:.3f} | {stat['real_mean']:.3f} | {stat['fake_mean']:.3f} | {stat['difference']:+.3f} |\n"
            
            md_content += "\n"
        
        md_content += f"""---

## 特征一致性分析

分析各模型在特征判断上的一致性：

### 高一致性特征 (所有模型区分度都较高)

"""
        
        # 计算特征一致性
        feature_consistency = {}
        for feature in self.feature_columns:
            discriminations = [all_stats[model][feature]['discrimination'] for model in models]
            avg_discrimination = np.mean(discriminations)
            std_discrimination = np.std(discriminations)
            feature_consistency[feature] = {
                'avg': avg_discrimination,
                'std': std_discrimination,
                'discriminations': discriminations
            }
        
        # 按平均区分度排序
        sorted_features = sorted(feature_consistency.items(), key=lambda x: x[1]['avg'], reverse=True)
        
        high_consistency = [(f, data) for f, data in sorted_features if data['avg'] >= 0.2 and data['std'] <= 0.1]
        
        if high_consistency:
            for feature, data in high_consistency:
                desc = self.feature_descriptions[feature]
                md_content += f"- **{desc}** (`{feature}`): 平均区分度 {data['avg']:.3f}, 标准差 {data['std']:.3f}\n"
        else:
            md_content += "- 没有发现高一致性特征\n"
        
        md_content += f"""

### 低一致性特征 (各模型判断差异较大)

"""
        
        low_consistency = [(f, data) for f, data in sorted_features if data['std'] >= 0.15]
        
        if low_consistency:
            for feature, data in low_consistency:
                desc = self.feature_descriptions[feature]
                discriminations_str = ", ".join([f"{d:.3f}" for d in data['discriminations']])
                md_content += f"- **{desc}** (`{feature}`): 标准差 {data['std']:.3f} (各模型: {discriminations_str})\n"
        else:
            md_content += "- 没有发现低一致性特征\n"
        
        md_content += f"""

---

## 模型推荐

基于分析结果的模型使用建议：

### 最佳整体表现模型

"""
        
        # 计算每个模型的整体表现分数
        model_scores = {}
        for model in models:
            stats = all_stats[model]
            # 计算平均区分度
            avg_discrimination = np.mean([stats[f]['discrimination'] for f in self.feature_columns])
            # 计算高区分度特征数量
            high_disc_count = sum(1 for f in self.feature_columns if stats[f]['discrimination'] >= 0.3)
            
            model_scores[model] = {
                'avg_discrimination': avg_discrimination,
                'high_disc_count': high_disc_count,
                'overall_score': avg_discrimination * 0.7 + (high_disc_count / len(self.feature_columns)) * 0.3
            }
        
        # 按总分排序
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1]['overall_score'], reverse=True)
        
        for i, (model, scores) in enumerate(sorted_models, 1):
            md_content += f"{i}. **{model}**: 整体分数 {scores['overall_score']:.3f} (平均区分度: {scores['avg_discrimination']:.3f}, 高区分度特征: {scores['high_disc_count']}个)\n"
        
        md_content += f"""

### 使用建议

1. **推荐使用**: {sorted_models[0][0]} - 整体表现最佳
2. **备选方案**: {sorted_models[1][0] if len(sorted_models) > 1 else '无'} - 次佳选择
3. **集成学习**: 可考虑结合多个模型的结果进行集成决策

---

## 分析说明

- **区分度**: 表示特征在区分真假评论方面的能力 (0-1，越高越好)
- **一致性**: 衡量不同模型对同一特征判断的相似程度
- **整体分数**: 综合平均区分度和高区分度特征数量的评分
- **建议**: 基于统计分析结果，实际应用时还需考虑计算成本和响应速度
"""
        
        return md_content


def main():
    """主函数"""
    generator = FeatureReportGenerator()
    
    # 获取CSV文件路径
    csv_path = input("请输入CSV文件路径: ").strip()
    
    if not os.path.exists(csv_path):
        print(f"文件不存在: {csv_path}")
        return
    
    generator.generate_report(csv_path)


if __name__ == "__main__":
    main()
