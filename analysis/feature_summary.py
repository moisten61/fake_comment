#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语言特征总结脚本
读取CSV文件并总结A、B评论的语言特征共同点
"""

import os
import sys
import csv
import asyncio
import aiohttp
from pathlib import Path
from typing import List, Dict, Any
import json
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt import FeatureExtractorPrompt
from api_config.model_setting import AVAILABLE_MODELS, DEFAULT_MODEL, API_CONFIG


class FeatureSummarizer:
    """语言特征总结器"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        
    def read_csv_file(self, csv_path: str) -> List[Dict[str, str]]:
        """读取CSV文件"""
        try:
            with open(csv_path, 'r', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                data = list(reader)
                print(f"成功读取CSV文件，共 {len(data)} 条记录")
                return data
        except Exception as e:
            print(f"读取CSV文件失败: {e}")
            return []
    
    def extract_analysis_columns(self, data: List[Dict[str, str]]) -> tuple[List[str], List[str]]:
        """提取A评论分析和B评论分析列"""
        a_analyses = []
        b_analyses = []
        
        for row in data:
            # 只处理成功的分析结果
            if row.get('状态') == '成功':
                a_analysis = row.get('A评论分析', '').strip()
                b_analysis = row.get('B评论分析', '').strip()
                
                if a_analysis and a_analysis != '分析失败':
                    a_analyses.append(a_analysis)
                if b_analysis and b_analysis != '分析失败':
                    b_analyses.append(b_analysis)
        
        print(f"提取到 {len(a_analyses)} 个A评论分析")
        print(f"提取到 {len(b_analyses)} 个B评论分析")
        
        return a_analyses, b_analyses
    
    def create_batches(self, analyses: List[str], batch_size: int = 10) -> List[List[str]]:
        """将分析结果分批处理"""
        batches = []
        for i in range(0, len(analyses), batch_size):
            batch = analyses[i:i + batch_size]
            batches.append(batch)
        
        print(f"创建了 {len(batches)} 个批次，每批最多 {batch_size} 个评论")
        return batches
    
    def format_features_for_prompt(self, analyses: List[str]) -> str:
        """将分析结果格式化为提示词所需的格式"""
        formatted_content = ""
        for i, analysis in enumerate(analyses, 1):
            formatted_content += f"评论{i}: {analysis}\n\n"
        return formatted_content.strip()
    
    async def call_llm_api(self, session: aiohttp.ClientSession, prompt: str, batch_type: str, batch_index: int) -> Dict[str, Any]:
        """调用大模型API"""
        model_config = AVAILABLE_MODELS[DEFAULT_MODEL]
        
        payload = {
            "model": model_config["name"],
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": model_config["max_tokens"],
            "temperature": model_config["temperature"],
            "top_p": model_config["top_p"]
        }
        
        headers = {
            "Authorization": f"Bearer {API_CONFIG['api_key']}",
            "Content-Type": "application/json",
            **API_CONFIG["headers"]
        }
        
        try:
            async with session.post(
                f"{API_CONFIG['base_url']}/chat/completions",
                json=payload,
                headers=headers
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    content = result["choices"][0]["message"]["content"]
                    return {
                        "batch_type": batch_type,
                        "batch_index": batch_index,
                        "success": True,
                        "content": content,
                        "error": None
                    }
                else:
                    error_text = await response.text()
                    return {
                        "batch_type": batch_type,
                        "batch_index": batch_index,
                        "success": False,
                        "content": None,
                        "error": f"HTTP {response.status}: {error_text}"
                    }
        except Exception as e:
            return {
                "batch_type": batch_type,
                "batch_index": batch_index,
                "success": False,
                "content": None,
                "error": str(e)
            }
    
    async def summarize_batches(self, batches: List[List[str]], batch_type: str) -> List[str]:
        """批量总结分析结果"""
        print(f"开始总结 {batch_type} 评论特征，共 {len(batches)} 个批次...")
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            
            for i, batch in enumerate(batches):
                # 格式化特征内容
                features_content = self.format_features_for_prompt(batch)
                
                # 使用用户提供的提示词模板
                prompt = FeatureExtractorPrompt.FeatureExtractor.format(
                    features=features_content
                )
                
                # 创建异步任务
                task = self.call_llm_api(session, prompt, batch_type, i)
                tasks.append(task)
            
            # 并发执行所有请求
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 提取成功的总结结果
            summaries = []
            for result in results:
                if isinstance(result, dict) and result.get("success"):
                    summaries.append(result["content"])
                else:
                    error_msg = result.get("error", "未知错误") if isinstance(result, dict) else str(result)
                    print(f"批次总结失败: {error_msg}")
                    summaries.append(f"总结失败: {error_msg}")
            
            return summaries
    
    def generate_markdown_report(self, a_summaries: List[str], b_summaries: List[str], csv_path: str) -> str:
        """生成Markdown报告"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        csv_filename = Path(csv_path).name
        
        md_content = f"""# 语言特征总结分析报告

## 基本信息

- **分析时间**: {timestamp}
- **数据源**: {csv_filename}
- **A类评论批次数**: {len(a_summaries)}
- **B类评论批次数**: {len(b_summaries)}
- **使用模型**: {DEFAULT_MODEL} ({AVAILABLE_MODELS[DEFAULT_MODEL]['name']})

---

## A类评论语言特征总结

"""
        
        # 添加A类评论总结
        for i, summary in enumerate(a_summaries, 1):
            md_content += f"### 批次 {i}\n\n{summary}\n\n---\n\n"
        
        md_content += """## B类评论语言特征总结

"""
        
        # 添加B类评论总结
        for i, summary in enumerate(b_summaries, 1):
            md_content += f"### 批次 {i}\n\n{summary}\n\n---\n\n"
        
        md_content += """## 分析说明

本报告基于CSV文件中的评论分析结果，使用大模型对语言特征进行批量总结。每个批次包含最多10个评论的语言特征分析，通过FeatureExtractorPrompt提示词进行特征提取和总结。

### 数据处理流程

1. 读取CSV文件中的"A评论分析"和"B评论分析"列
2. 过滤掉分析失败的记录
3. 将评论分析结果按10个一组分批处理
4. 使用大模型对每批数据进行特征总结
5. 生成结构化的Markdown报告

### 注意事项

- 仅处理状态为"成功"的分析记录
- 批次处理有助于提高分析质量和处理效率
- 总结结果反映了每批评论的共同语言特征模式
"""
        
        return md_content
    
    def save_markdown_report(self, md_content: str, csv_path: str):
        """保存Markdown报告"""
        csv_filename = Path(csv_path).stem
        output_filename = f"feature_summary_{csv_filename}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        output_path = self.base_dir / output_filename
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(md_content)
            print(f"报告已保存到: {output_path}")
        except Exception as e:
            print(f"保存报告失败: {e}")
    
    async def run_summary(self):
        """运行完整的总结流程"""
        print("=" * 60)
        print("语言特征总结分析工具")
        print("=" * 60)
        
        # 获取CSV文件路径
        csv_path = input("请输入CSV文件路径: ").strip()
        
        if not os.path.exists(csv_path):
            print(f"文件不存在: {csv_path}")
            return
        
        # 读取CSV文件
        data = self.read_csv_file(csv_path)
        if not data:
            print("无法读取CSV文件或文件为空")
            return
        
        # 提取分析列
        a_analyses, b_analyses = self.extract_analysis_columns(data)
        
        if not a_analyses and not b_analyses:
            print("未找到有效的分析结果")
            return
        
        # 创建批次
        a_batches = self.create_batches(a_analyses) if a_analyses else []
        b_batches = self.create_batches(b_analyses) if b_analyses else []
        
        # 并发总结所有批次
        tasks = []
        if a_batches:
            tasks.append(self.summarize_batches(a_batches, "A类"))
        if b_batches:
            tasks.append(self.summarize_batches(b_batches, "B类"))
        
        if not tasks:
            print("没有需要总结的批次")
            return
        
        results = await asyncio.gather(*tasks)
        
        # 分配结果
        a_summaries = results[0] if a_batches else []
        b_summaries = results[1] if len(results) > 1 else results[0] if b_batches and not a_batches else []
        
        # 生成并保存报告
        md_content = self.generate_markdown_report(a_summaries, b_summaries, csv_path)
        self.save_markdown_report(md_content, csv_path)
        
        print("\n" + "=" * 60)
        print("总结分析完成!")
        print(f"A类评论总结批次: {len(a_summaries)}")
        print(f"B类评论总结批次: {len(b_summaries)}")
        print("=" * 60)


async def main():
    """主函数"""
    summarizer = FeatureSummarizer()
    await summarizer.run_summary()


if __name__ == "__main__":
    asyncio.run(main())
