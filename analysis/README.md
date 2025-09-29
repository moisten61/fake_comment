# 评论分析工具

这个工具用于分析酒店评论的语言特征，通过调用大模型来比较真实评论和虚假评论的语言特点。

## 功能特性

- 从数据集中随机提取真实评论（A类）和虚假评论（B类）
- 自动配对评论进行比较分析
- 使用大模型并发分析评论的语言特征
- 解析XML格式的分析结果
- 输出详细的CSV报告

## 数据源

- **真实评论 (A类)**: `data/op_spam_v1.4/positive_polarity/truthful_from_TripAdvisor/`
- **虚假评论 (B类)**: `data/op_spam_v1.4/positive_polarity/deceptive_from_MTurk/`

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

1. 确保API配置正确（在 `api_config/model_setting.py` 中）
2. 运行分析脚本：

```bash
cd analysis
python comment_analysis.py
```

3. 按提示输入要分析的评论数量
4. 等待分析完成，结果将保存为CSV文件

## 输出文件

分析结果会保存到 `comment_analysis_results_{数量}pairs.csv` 文件中，包含以下列：

- **序号**: 配对编号
- **原始评论A**: 真实评论内容
- **原始评论B**: 虚假评论内容  
- **A评论分析**: 大模型对真实评论的语言特征分析
- **B评论分析**: 大模型对虚假评论的语言特征分析
- **状态**: 分析是否成功
- **错误信息**: 如果失败，显示错误详情

## 配置说明

### 模型配置

脚本使用 `api_config/model_setting.py` 中的配置：
- 默认模型: `gemini-2.5-flash`
- API地址: OpenRouter
- 支持多种模型选择

### 提示词配置

分析提示词在 `prompt.py` 中的 `AnalysisPrompt.Analysis` 定义：
- 要求模型分析语言特征而非内容细节
- 使用XML格式返回结果
- 分别分析A、B两个评论的特点

## 技术特点

- **异步并发**: 使用 `aiohttp` 实现高效的并发API调用
- **错误处理**: 完善的异常处理和错误记录
- **XML解析**: 使用正则表达式安全解析XML响应
- **随机采样**: 确保数据的随机性和代表性

## 注意事项

- 确保网络连接正常，能够访问API服务
- API调用可能需要时间，请耐心等待
- 大批量分析时注意API调用限制
- 确保有足够的磁盘空间保存结果文件
