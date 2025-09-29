#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评论分析脚本
随机提取评论并使用大模型进行语言特征分析
"""

import os
import sys
import random
import csv
import asyncio
import aiohttp
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple, Dict, Any
import json
import re

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt import AnalysisPrompt
from api_config.model_setting import AVAILABLE_MODELS, DEFAULT_MODEL, API_CONFIG


class CommentAnalyzer:
    """评论分析器"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.truthful_dir = self.base_dir / "data/op_spam_v1.4/positive_polarity/truthful_from_TripAdvisor"
        self.deceptive_dir = self.base_dir / "data/op_spam_v1.4/positive_polarity/deceptive_from_MTurk"
        self.results = []
        
    def get_all_comment_files(self, directory: Path) -> List[Path]:
        """获取目录下所有评论文件"""
        comment_files = []
        for fold_dir in directory.iterdir():
            if fold_dir.is_dir() and fold_dir.name.startswith('fold'):
                for txt_file in fold_dir.glob('*.txt'):
                    comment_files.append(txt_file)
        return comment_files
    
    def read_comment(self, file_path: Path) -> str:
        """读取评论内容"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except Exception as e:
            print(f"读取文件 {file_path} 失败: {e}")
            return ""
    
    def extract_random_comments(self, num_comments: int) -> Tuple[List[str], List[str]]:
        """随机提取指定数量的评论"""
        print("正在扫描评论文件...")
        
        # 获取所有评论文件
        truthful_files = self.get_all_comment_files(self.truthful_dir)
        deceptive_files = self.get_all_comment_files(self.deceptive_dir)
        
        print(f"找到 {len(truthful_files)} 个真实评论文件")
        print(f"找到 {len(deceptive_files)} 个虚假评论文件")
        
        # 随机选择文件
        selected_truthful = random.sample(truthful_files, min(num_comments, len(truthful_files)))
        selected_deceptive = random.sample(deceptive_files, min(num_comments, len(deceptive_files)))
        
        # 读取评论内容
        truthful_comments = []
        deceptive_comments = []
        
        print("正在读取真实评论...")
        for file_path in selected_truthful:
            comment = self.read_comment(file_path)
            if comment:
                truthful_comments.append(comment)
        
        print("正在读取虚假评论...")
        for file_path in selected_deceptive:
            comment = self.read_comment(file_path)
            if comment:
                deceptive_comments.append(comment)
        
        print(f"成功读取 {len(truthful_comments)} 个真实评论")
        print(f"成功读取 {len(deceptive_comments)} 个虚假评论")
        
        return truthful_comments, deceptive_comments
    
    def create_comment_pairs(self, truthful_comments: List[str], deceptive_comments: List[str]) -> List[Tuple[str, str]]:
        """创建评论配对"""
        pairs = []
        min_count = min(len(truthful_comments), len(deceptive_comments))
        
        # 随机打乱两个列表
        shuffled_truthful = truthful_comments.copy()
        shuffled_deceptive = deceptive_comments.copy()
        random.shuffle(shuffled_truthful)
        random.shuffle(shuffled_deceptive)
        
        # 创建配对
        for i in range(min_count):
            pairs.append((shuffled_truthful[i], shuffled_deceptive[i]))
        
        print(f"创建了 {len(pairs)} 个评论配对")
        return pairs
    
    async def call_llm_api(self, session: aiohttp.ClientSession, prompt: str, pair_index: int) -> Dict[str, Any]:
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
                        "pair_index": pair_index,
                        "success": True,
                        "content": content,
                        "error": None
                    }
                else:
                    error_text = await response.text()
                    return {
                        "pair_index": pair_index,
                        "success": False,
                        "content": None,
                        "error": f"HTTP {response.status}: {error_text}"
                    }
        except Exception as e:
            return {
                "pair_index": pair_index,
                "success": False,
                "content": None,
                "error": str(e)
            }
    
    def parse_xml_response(self, content: str) -> Tuple[str, str]:
        """解析XML格式的响应"""
        try:
            # 清理内容，移除可能的markdown代码块标记
            content = re.sub(r'```xml\s*', '', content)
            content = re.sub(r'```\s*$', '', content)
            content = content.strip()
            
            # 尝试直接使用正则表达式提取
            a_comment_match = re.search(r'<A_comment>(.*?)</A_comment>', content, re.DOTALL)
            b_comment_match = re.search(r'<B_comment>(.*?)</B_comment>', content, re.DOTALL)
            
            a_comment = a_comment_match.group(1).strip() if a_comment_match else "解析失败"
            b_comment = b_comment_match.group(1).strip() if b_comment_match else "解析失败"
            
            return a_comment, b_comment
            
        except Exception as e:
            print(f"XML解析失败: {e}")
            print(f"原始内容: {content[:200]}...")
            return "解析失败", "解析失败"
    
    async def analyze_comments_batch(self, comment_pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """批量分析评论"""
        print(f"开始并发分析 {len(comment_pairs)} 对评论...")
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            
            for i, (comment_a, comment_b) in enumerate(comment_pairs):
                # 填充提示词模板
                prompt = AnalysisPrompt.Analysis.format(
                    comment_A=comment_a,
                    comment_B=comment_b
                )
                
                # 创建异步任务
                task = self.call_llm_api(session, prompt, i)
                tasks.append(task)
            
            # 并发执行所有请求
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            return results
    
    def save_results_to_csv(self, comment_pairs: List[Tuple[str, str]], api_results: List[Dict[str, Any]], output_file: str):
        """保存结果到CSV文件"""
        print(f"正在保存结果到 {output_file}...")
        
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['序号', '原始评论A', '原始评论B', 'A评论分析', 'B评论分析', '状态', '错误信息']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            
            for i, (comment_a, comment_b) in enumerate(comment_pairs):
                # 查找对应的API结果
                api_result = None
                for result in api_results:
                    if isinstance(result, dict) and result.get("pair_index") == i:
                        api_result = result
                        break
                
                if api_result and api_result.get("success"):
                    # 解析XML响应
                    a_analysis, b_analysis = self.parse_xml_response(api_result["content"])
                    status = "成功"
                    error_msg = ""
                else:
                    a_analysis = "分析失败"
                    b_analysis = "分析失败"
                    status = "失败"
                    error_msg = api_result.get("error", "未知错误") if api_result else "未找到结果"
                
                writer.writerow({
                    '序号': i + 1,
                    '原始评论A': comment_a,
                    '原始评论B': comment_b,
                    'A评论分析': a_analysis,
                    'B评论分析': b_analysis,
                    '状态': status,
                    '错误信息': error_msg
                })
        
        print(f"结果已保存到 {output_file}")
    
    async def run_analysis(self):
        """运行完整的分析流程"""
        print("=" * 60)
        print("评论语言特征分析工具")
        print("=" * 60)
        
        # 获取用户输入
        while True:
            try:
                num_comments = int(input("请输入要分析的评论数量: "))
                if num_comments <= 0:
                    print("请输入大于0的数字")
                    continue
                break
            except ValueError:
                print("请输入有效的数字")
        
        # 设置随机种子（可选）
        random.seed(42)
        
        # 提取评论
        truthful_comments, deceptive_comments = self.extract_random_comments(num_comments)
        
        if not truthful_comments or not deceptive_comments:
            print("无法提取到足够的评论，程序退出")
            return
        
        # 创建配对
        comment_pairs = self.create_comment_pairs(truthful_comments, deceptive_comments)
        
        if not comment_pairs:
            print("无法创建评论配对，程序退出")
            return
        
        # 批量分析
        api_results = await self.analyze_comments_batch(comment_pairs)
        
        # 生成输出文件名
        output_file = f"comment_analysis_results_{num_comments}pairs.csv"
        output_path = self.base_dir / "analysis" / output_file
        
        # 保存结果
        self.save_results_to_csv(comment_pairs, api_results, output_path)
        
        # 统计结果
        success_count = sum(1 for result in api_results 
                          if isinstance(result, dict) and result.get("success"))
        
        print("\n" + "=" * 60)
        print("分析完成!")
        print(f"总配对数: {len(comment_pairs)}")
        print(f"成功分析: {success_count}")
        print(f"失败分析: {len(comment_pairs) - success_count}")
        print(f"结果文件: {output_path}")
        print("=" * 60)


async def main():
    """主函数"""
    analyzer = CommentAnalyzer()
    await analyzer.run_analysis()


if __name__ == "__main__":
    asyncio.run(main())
