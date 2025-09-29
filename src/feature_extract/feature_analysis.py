#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评论特征分析脚本
使用FeatureEngineerPrompt分析评论的各种语言特征
"""

import os
import sys
import random
import csv
import asyncio
import aiohttp
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

# 获取项目根目录和当前目录
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))

# 添加路径到Python路径
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)

# 调试信息已移除

from src_prompt import FeatureEngineerPrompt
from api_config.model_setting import AVAILABLE_MODELS, DEFAULT_MODEL, API_CONFIG


class FeatureAnalyzer:
    """评论特征分析器"""
    
    def __init__(self):
        # 获取项目根目录 (feature_extract的父级的父级)
        self.base_dir = Path(__file__).parent.parent.parent
        self.truthful_dir = self.base_dir / "data/op_spam_v1.4/positive_polarity/truthful_from_TripAdvisor"
        self.deceptive_dir = self.base_dir / "data/op_spam_v1.4/positive_polarity/deceptive_from_MTurk"
        
        # 验证数据目录是否存在
        if not self.truthful_dir.exists():
            raise FileNotFoundError(f"真实评论目录不存在: {self.truthful_dir}")
        if not self.deceptive_dir.exists():
            raise FileNotFoundError(f"虚假评论目录不存在: {self.deceptive_dir}")
        
        # 定义所有特征列
        self.feature_columns = [
            "if_story", "if_process", "if_recommend_natural", "if_oral", "if_natural",
            "if_short_long", "if_personal", "if_friend", "if_both_sides", "if_hesitant",
            "if_details", "if_grammar_error", "if_subjective", "if_logical_jump",
            "if_structured", "if_logical", "if_emotional", "if_brief", "if_promote",
            "if_too_positive", "if_parallel_short", "if_persuasive"
        ]
    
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
    
    def sample_comments(self, num_comments: int) -> List[Dict[str, Any]]:
        """从两个目录中平衡采样评论"""
        print("正在扫描评论文件...")
        
        # 获取所有评论文件
        truthful_files = self.get_all_comment_files(self.truthful_dir)
        deceptive_files = self.get_all_comment_files(self.deceptive_dir)
        
        print(f"找到 {len(truthful_files)} 个真实评论文件")
        print(f"找到 {len(deceptive_files)} 个虚假评论文件")
        
        # 确保有足够的文件
        max_per_type = min(num_comments, len(truthful_files), len(deceptive_files))
        
        if max_per_type < num_comments:
            print(f"警告: 每类最多只能采样 {max_per_type} 个评论")
        
        # 随机采样
        selected_truthful = random.sample(truthful_files, max_per_type)
        selected_deceptive = random.sample(deceptive_files, max_per_type)
        
        # 构建评论数据列表
        comments_data = []
        
        print("正在读取真实评论...")
        for file_path in selected_truthful:
            comment_text = self.read_comment(file_path)
            if comment_text:
                comments_data.append({
                    'comment_text': comment_text,
                    'is_fake': 0,  # 真实评论标记为0
                    'source_file': str(file_path.name)
                })
        
        print("正在读取虚假评论...")
        for file_path in selected_deceptive:
            comment_text = self.read_comment(file_path)
            if comment_text:
                comments_data.append({
                    'comment_text': comment_text,
                    'is_fake': 1,  # 虚假评论标记为1
                    'source_file': str(file_path.name)
                })
        
        # 随机打乱顺序
        random.shuffle(comments_data)
        
        print(f"成功采样 {len(comments_data)} 个评论")
        print(f"其中真实评论: {sum(1 for c in comments_data if c['is_fake'] == 0)} 个")
        print(f"其中虚假评论: {sum(1 for c in comments_data if c['is_fake'] == 1)} 个")
        
        return comments_data
    
    async def call_llm_api(self, session: aiohttp.ClientSession, comment_text: str, comment_index: int, model_name: str = None) -> Dict[str, Any]:
        """调用大模型API分析评论特征"""
        if model_name is None:
            model_name = DEFAULT_MODEL
        model_config = AVAILABLE_MODELS[model_name]
        
        # 使用FeatureEngineerPrompt模板
        prompt = FeatureEngineerPrompt.FeatureEngineer.format(comment=comment_text)
        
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
                        "comment_index": comment_index,
                        "success": True,
                        "content": content,
                        "error": None
                    }
                else:
                    error_text = await response.text()
                    return {
                        "comment_index": comment_index,
                        "success": False,
                        "content": None,
                        "error": f"HTTP {response.status}: {error_text}"
                    }
        except Exception as e:
            return {
                "comment_index": comment_index,
                "success": False,
                "content": None,
                "error": str(e)
            }
    
    def parse_json_response(self, content: str) -> Dict[str, int]:
        """解析JSON响应并转换True/False为1/0"""
        try:
            # 清理内容，移除可能的markdown代码块标记
            content = content.strip()
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            # 解析JSON
            json_data = json.loads(content)
            
            # 转换True/False为1/0
            parsed_features = {}
            for feature in self.feature_columns:
                value = json_data.get(feature, "")
                if isinstance(value, bool):
                    parsed_features[feature] = 1 if value else 0
                elif isinstance(value, str):
                    value_lower = value.lower().strip()
                    if value_lower == "true":
                        parsed_features[feature] = 1
                    elif value_lower == "false":
                        parsed_features[feature] = 0
                    else:
                        parsed_features[feature] = -1  # 无法解析的值
                else:
                    parsed_features[feature] = -1  # 无法解析的值
            
            return parsed_features
            
        except Exception as e:
            print(f"JSON解析失败: {e}")
            print(f"原始内容: {content[:200]}...")
            # 返回默认值
            return {feature: -1 for feature in self.feature_columns}
    
    async def analyze_comments_batch(self, comments_data: List[Dict[str, Any]], model_name: str = None) -> List[Dict[str, Any]]:
        """批量分析评论特征"""
        if model_name is None:
            model_name = DEFAULT_MODEL
            
        print(f"开始并发分析 {len(comments_data)} 个评论... (使用模型: {model_name})")
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            
            for i, comment_data in enumerate(comments_data):
                # 创建异步任务
                task = self.call_llm_api(session, comment_data['comment_text'], i, model_name)
                tasks.append(task)
            
            # 并发执行所有请求
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            return results
    
    def save_results_to_csv(self, comments_data: List[Dict[str, Any]], api_results: List[Dict[str, Any]], output_file: str, model_name: str = None):
        """保存结果到CSV文件"""
        print(f"正在保存结果到 {output_file}...")
        
        if model_name is None:
            model_name = DEFAULT_MODEL
        
        # 定义CSV列名
        fieldnames = ['comment_text', 'is_fake', 'source_file', 'model_used'] + self.feature_columns + ['analysis_status', 'error_message']
        
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, comment_data in enumerate(comments_data):
                # 查找对应的API结果
                api_result = None
                for result in api_results:
                    if isinstance(result, dict) and result.get("comment_index") == i:
                        api_result = result
                        break
                
                # 构建输出行
                row = {
                    'comment_text': comment_data['comment_text'],
                    'is_fake': comment_data['is_fake'],
                    'source_file': comment_data['source_file'],
                    'model_used': model_name
                }
                
                if api_result and api_result.get("success"):
                    # 解析特征
                    features = self.parse_json_response(api_result["content"])
                    row.update(features)
                    row['analysis_status'] = '成功'
                    row['error_message'] = ''
                else:
                    # 分析失败，填入默认值
                    for feature in self.feature_columns:
                        row[feature] = -1
                    row['analysis_status'] = '失败'
                    row['error_message'] = api_result.get("error", "未知错误") if api_result else "未找到结果"
                
                writer.writerow(row)
        
        print(f"结果已保存到 {output_file}")
    
    def save_multi_model_results_to_csv(self, comments_data: List[Dict[str, Any]], all_analysis_results: List[Tuple[str, List[Dict[str, Any]]]], output_file: str):
        """保存多模型整合结果到单个CSV文件"""
        print(f"正在保存多模型整合结果到 {output_file}...")
        
        # 定义CSV列名
        fieldnames = ['comment_text', 'is_fake', 'source_file', 'model_used'] + self.feature_columns + ['analysis_status', 'error_message']
        
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            # 为每个评论和每个模型的组合写入一行
            for comment_idx, comment_data in enumerate(comments_data):
                for model_name, api_results in all_analysis_results:
                    # 查找对应的API结果
                    api_result = None
                    for result in api_results:
                        if isinstance(result, dict) and result.get("comment_index") == comment_idx:
                            api_result = result
                            break
                    
                    # 构建输出行
                    row = {
                        'comment_text': comment_data['comment_text'],
                        'is_fake': comment_data['is_fake'],
                        'source_file': comment_data['source_file'],
                        'model_used': model_name
                    }
                    
                    if api_result and api_result.get("success"):
                        # 解析特征
                        features = self.parse_json_response(api_result["content"])
                        row.update(features)
                        row['analysis_status'] = '成功'
                        row['error_message'] = ''
                    else:
                        # 分析失败，填入默认值
                        for feature in self.feature_columns:
                            row[feature] = -1
                        row['analysis_status'] = '失败'
                        row['error_message'] = api_result.get("error", "未知错误") if api_result else "未找到结果"
                    
                    writer.writerow(row)
        
        print(f"多模型整合结果已保存到 {output_file}")
        
        # 统计信息
        total_rows = len(comments_data) * len(all_analysis_results)
        print(f"总记录数: {total_rows} 行 ({len(comments_data)} 个评论 × {len(all_analysis_results)} 个模型)")
    
    async def analyze_all_models_concurrent(self, comments_data: List[Dict[str, Any]], models: List[str]) -> List[Dict[str, Any]]:
        """并发分析所有模型和评论的组合"""
        async with aiohttp.ClientSession() as session:
            tasks = []
            
            # 为每个评论和每个模型的组合创建任务
            for comment_idx, comment_data in enumerate(comments_data):
                for model_name in models:
                    task = self.call_llm_api_with_model_info(
                        session, 
                        comment_data['comment_text'], 
                        comment_idx, 
                        model_name
                    )
                    tasks.append(task)
            
            print(f"创建了 {len(tasks)} 个并发任务")
            
            # 并发执行所有请求
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            return results
    
    async def call_llm_api_with_model_info(self, session: aiohttp.ClientSession, comment_text: str, comment_index: int, model_name: str) -> Dict[str, Any]:
        """调用大模型API并包含模型信息"""
        model_config = AVAILABLE_MODELS[model_name]
        
        # 使用FeatureEngineerPrompt模板
        prompt = FeatureEngineerPrompt.FeatureEngineer.format(comment=comment_text)
        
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
                        "comment_index": comment_index,
                        "model_name": model_name,
                        "success": True,
                        "content": content,
                        "error": None
                    }
                else:
                    error_text = await response.text()
                    return {
                        "comment_index": comment_index,
                        "model_name": model_name,
                        "success": False,
                        "content": None,
                        "error": f"HTTP {response.status}: {error_text}"
                    }
        except Exception as e:
            return {
                "comment_index": comment_index,
                "model_name": model_name,
                "success": False,
                "content": None,
                "error": str(e)
            }
    
    def save_concurrent_results_to_csv(self, comments_data: List[Dict[str, Any]], all_results: List[Dict[str, Any]], output_file: str):
        """保存并发分析结果到CSV文件"""
        print(f"正在保存并发分析结果到 {output_file}...")
        
        # 定义CSV列名
        fieldnames = ['comment_text', 'is_fake', 'source_file', 'model_used'] + self.feature_columns + ['analysis_status', 'error_message']
        
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            # 按评论索引和模型组织结果
            for comment_idx, comment_data in enumerate(comments_data):
                # 找到该评论的所有模型结果
                comment_results = [r for r in all_results 
                                 if isinstance(r, dict) and r.get("comment_index") == comment_idx]
                
                # 按模型名称排序以保持一致性
                comment_results.sort(key=lambda x: x.get("model_name", ""))
                
                for result in comment_results:
                    model_name = result.get("model_name", "unknown")
                    
                    # 构建输出行
                    row = {
                        'comment_text': comment_data['comment_text'],
                        'is_fake': comment_data['is_fake'],
                        'source_file': comment_data['source_file'],
                        'model_used': model_name
                    }
                    
                    if result.get("success"):
                        # 解析特征
                        features = self.parse_json_response(result["content"])
                        row.update(features)
                        row['analysis_status'] = '成功'
                        row['error_message'] = ''
                    else:
                        # 分析失败，填入默认值
                        for feature in self.feature_columns:
                            row[feature] = -1
                        row['analysis_status'] = '失败'
                        row['error_message'] = result.get("error", "未知错误")
                    
                    writer.writerow(row)
        
        print(f"并发分析结果已保存到 {output_file}")
        
        # 统计信息
        total_rows = len(comments_data) * len(set(r.get("model_name") for r in all_results if isinstance(r, dict)))
        success_count = sum(1 for r in all_results if isinstance(r, dict) and r.get("success"))
        print(f"总记录数: {total_rows} 行")
        print(f"成功API调用: {success_count}/{len(all_results)} ({success_count/len(all_results)*100:.1f}%)")
    
    async def run_analysis(self):
        """运行完整的分析流程"""
        print("=" * 60)
        print("评论特征分析工具")
        print("=" * 60)
        
        # 获取用户输入
        while True:
            try:
                num_comments = int(input("请输入要分析的评论数量（每类）: "))
                if num_comments <= 0:
                    print("请输入大于0的数字")
                    continue
                break
            except ValueError:
                print("请输入有效的数字")
        
        # 选择分析模式
        print("\n分析模式选择:")
        print("1. 单模型模式 (使用默认模型)")
        print("2. 多模型模式 (使用所有可用模型)")
        
        while True:
            mode = input("请选择模式 (1 或 2): ").strip()
            if mode in ['1', '2']:
                break
            print("请输入 1 或 2")
        
        multi_model = (mode == '2')
        
        # 设置随机种子（可选）
        random.seed(42)
        
        # 采样评论
        comments_data = self.sample_comments(num_comments)
        
        if not comments_data:
            print("无法采样到评论，程序退出")
            return
        
        if multi_model:
            await self.run_multi_model_analysis(comments_data, num_comments)
        else:
            await self.run_single_model_analysis(comments_data, num_comments)
    
    async def run_single_model_analysis(self, comments_data: List[Dict[str, Any]], num_comments: int):
        """运行单模型分析"""
        print(f"使用模型: {DEFAULT_MODEL}")
        
        # 批量分析
        api_results = await self.analyze_comments_batch(comments_data, DEFAULT_MODEL)
        
        # 生成输出文件名
        output_file = f"feature_analysis_results_{num_comments}x2_{DEFAULT_MODEL}.csv"
        output_path = self.base_dir / "src" / output_file
        
        # 保存结果
        self.save_results_to_csv(comments_data, api_results, output_path, DEFAULT_MODEL)
        
        # 统计结果
        success_count = sum(1 for result in api_results 
                          if isinstance(result, dict) and result.get("success"))
        
        print("\n" + "=" * 60)
        print("分析完成!")
        print(f"总评论数: {len(comments_data)}")
        print(f"成功分析: {success_count}")
        print(f"失败分析: {len(comments_data) - success_count}")
        print(f"结果文件: {output_path}")
        print("=" * 60)
        
        # 自动生成报告
        await self.generate_report(str(output_path))
        
        # 显示特征统计
        if success_count > 0:
            print("\n特征列说明:")
            for feature in self.feature_columns:
                print(f"  {feature}: 1=True, 0=False, -1=解析失败")
    
    async def run_multi_model_analysis(self, comments_data: List[Dict[str, Any]], num_comments: int):
        """运行多模型并发分析"""
        models = list(AVAILABLE_MODELS.keys())
        print(f"将并发使用 {len(models)} 个模型进行分析: {', '.join(models)}")
        print(f"总任务数: {len(comments_data)} 个评论 × {len(models)} 个模型 = {len(comments_data) * len(models)} 个API调用")
        
        # 并发分析所有模型
        print("\n开始并发分析所有模型...")
        all_analysis_results = await self.analyze_all_models_concurrent(comments_data, models)
        
        # 统计结果
        all_results = []
        for model_name in models:
            model_results = [result for result in all_analysis_results if result.get("model_name") == model_name]
            success_count = sum(1 for result in model_results if result.get("success"))
            all_results.append((model_name, success_count, len(comments_data)))
            print(f"模型 {model_name}: 成功分析 {success_count}/{len(comments_data)} 个评论")
        
        # 生成整合的CSV文件
        output_file = f"feature_analysis_results_{num_comments}x2_multi_model.csv"
        output_path = self.base_dir / "src" / output_file
        self.save_concurrent_results_to_csv(comments_data, all_analysis_results, output_path)
        
        print("\n" + "=" * 60)
        print("多模型并发分析完成!")
        print("各模型分析结果:")
        for model_name, success, total in all_results:
            print(f"  {model_name}: {success}/{total} ({success/total*100:.1f}%)")
        print(f"整合结果文件: {output_path}")
        print("=" * 60)
        
        # 生成多模型对比报告
        await self.generate_multi_model_report([str(output_path)])
    
    async def generate_report(self, csv_path: str):
        """生成单个CSV文件的分析报告"""
        try:
            from feature_report import FeatureReportGenerator
            print(f"\n正在生成分析报告...")
            generator = FeatureReportGenerator()
            generator.generate_report(csv_path)
        except Exception as e:
            print(f"生成报告失败: {e}")
    
    async def generate_multi_model_report(self, csv_files: List[str]):
        """生成多模型对比报告"""
        try:
            from feature_report import FeatureReportGenerator
            print(f"\n正在生成多模型对比报告...")
            generator = FeatureReportGenerator()
            generator.generate_multi_model_report(csv_files)
        except Exception as e:
            print(f"生成多模型对比报告失败: {e}")


async def main():
    """主函数"""
    analyzer = FeatureAnalyzer()
    await analyzer.run_analysis()


if __name__ == "__main__":
    asyncio.run(main())
