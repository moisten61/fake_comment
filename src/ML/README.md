# AI虚假评论检测 - 机器学习分类器

这个模块实现了多种机器学习算法来分类虚假评论，包括6种经典算法的对比分析。

## 支持的算法

1. **逻辑回归 (Logistic Regression)**
   - 优点：简单快速，参数少，小样本友好
   - 适用：线性可分的二分类问题

2. **朴素贝叶斯 (Naive Bayes)**
   - 优点：基于概率统计，计算高效，小样本适应性好
   - 适用：文本分类，特征独立性假设成立时

3. **K近邻 (K-Nearest Neighbors)**
   - 优点：非参数模型，无需训练，实现简单
   - 适用：特征维度不高的场景

4. **决策树 (Decision Tree)**
   - 优点：直观可解释，不需要大量数据
   - 注意：容易过拟合，需要剪枝控制

5. **支持向量机 (Support Vector Machine)**
   - 优点：高维空间表现好，小样本泛化能力强
   - 适用：中小型数据集，高维特征

6. **线性判别分析 (Linear Discriminant Analysis)**
   - 优点：降维同时保留分类信息，适合小样本
   - 适用：多分类问题，高斯分布假设

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements_ml.txt
```

### 2. 运行分类器

```bash
python run_classification.py
```

或者直接运行主脚本：

```bash
python ml_classification.py
```

### 3. 输入数据文件

程序会提示输入CSV数据文件路径，例如：
```
src/feature_extract/feature_analysis_results_100x2_gpt-5-chat.csv
```

### 4. 设置参数

- 选择测试集比例（默认0.2，即20%）
- 程序会自动训练所有6种算法并对比结果

## 输出结果

程序会生成以下文件：

1. **CSV结果文件**: `ml_classification_results_YYYYMMDD_HHMMSS.csv`
   - 包含所有模型的性能指标对比

2. **详细报告**: `ml_classification_report_YYYYMMDD_HHMMSS.md`
   - 包含数据集信息、模型对比、最佳模型分析等

## 评估指标

- **准确率 (Accuracy)**: 正确预测的比例
- **精确率 (Precision)**: 预测为正类中实际为正类的比例
- **召回率 (Recall)**: 实际正类中被正确预测的比例
- **F1分数**: 精确率和召回率的调和平均
- **AUC**: ROC曲线下的面积
- **交叉验证**: 5折交叉验证的平均准确率

## 数据要求

CSV文件应包含以下列：

- `is_fake`: 目标变量 (0=真实评论, 1=虚假评论)
- 22个特征列：`if_story`, `if_process`, `if_recommend_natural` 等

## 示例输出

```
最佳模型: 支持向量机
最高准确率: 0.8750
对应F1分数: 0.8571

所有模型准确率排名:
1. 支持向量机: 0.8750
2. 逻辑回归: 0.8500
3. 线性判别分析: 0.8250
4. 决策树: 0.8000
5. 朴素贝叶斯: 0.7750
6. K近邻: 0.7500
```
