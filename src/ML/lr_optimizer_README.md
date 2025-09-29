# 逻辑回归优化器 - 目标90%以上性能

专门针对AI虚假评论检测任务优化的逻辑回归分类器，通过先进的特征工程和超参数调优，目标是将综合性能提升到90%以上。

## 🎯 核心特性

### 1. 高级特征工程
- **特征组合**: 真实性评分、虚假性评分、语言特征评分
- **特征比值**: 真实/虚假特征比例分析
- **交互特征**: 故事×细节、情感×劝说等交互项
- **统计特征**: 特征密度、总特征数等

### 2. 智能超参数优化
- **两阶段优化**: 随机搜索 + 精细网格搜索
- **多维度调优**: 正则化、求解器、类别权重、特征选择
- **交叉验证**: 5折分层交叉验证确保稳定性

### 3. 全面性能评估
- **综合性能指标**: 准确率(40%) + F1分数(40%) + AUC(20%)
- **多角度评估**: 精确率、召回率、交叉验证稳定性
- **目标导向**: 明确的90%性能目标

### 4. 深度分析功能
- **特征重要性**: 逻辑回归系数分析
- **可视化图表**: 混淆矩阵、ROC曲线、特征重要性、性能雷达图
- **详细报告**: Markdown格式的完整分析报告

## 🚀 快速开始

### 方法1: 使用快速启动脚本
```bash
cd src/ML
python run_lr_optimizer.py
```

### 方法2: 直接运行优化器
```bash
cd src/ML
python logistic_regression_optimizer.py
```

## 📊 优化策略

### 1. 特征工程策略
- **真实性特征组合**: `if_story + if_process + if_personal + if_friend + ...`
- **虚假性特征组合**: `if_structured + if_logical + if_promote + if_persuasive + ...`
- **比值特征**: `authentic_score / fake_score`
- **交互特征**: 关键特征的乘积组合

### 2. 超参数搜索空间
```python
{
    'C': [0.001, 100],           # 正则化强度
    'penalty': ['l1', 'l2', 'elasticnet'],  # 正则化类型
    'solver': ['liblinear', 'saga'],        # 求解器
    'class_weight': [None, 'balanced', custom],  # 类别权重
    'feature_selection': [10, 30],          # 特征选择数量
}
```

### 3. 性能优化技术
- **类别平衡**: 自动计算最优类别权重
- **特征选择**: 基于F统计量的特征筛选
- **标准化**: 多种标准化方法对比(Standard, Robust, MinMax)
- **正则化**: L1、L2、ElasticNet正则化防止过拟合

## 📈 预期性能

### 目标指标
- **综合性能**: ≥ 90%
- **准确率**: ≥ 85%
- **F1分数**: ≥ 85%
- **AUC**: ≥ 88%
- **交叉验证稳定性**: 标准差 < 5%

### 性能计算公式
```
综合性能 = 准确率 × 0.4 + F1分数 × 0.4 + AUC × 0.2
```

## 📋 输出文件

运行后会生成以下文件：

1. **可视化图表**: `logistic_regression_analysis_YYYYMMDD_HHMMSS.png`
   - 混淆矩阵
   - ROC曲线
   - 特征重要性图
   - 性能雷达图

2. **详细报告**: `logistic_regression_optimization_report_YYYYMMDD_HHMMSS.md`
   - 数据集信息
   - 最佳超参数
   - 性能评估结果
   - 特征重要性分析
   - 优化建议

## 🔧 技术细节

### 关键算法组件
```python
Pipeline([
    ('scaler', StandardScaler/RobustScaler/MinMaxScaler),
    ('feature_selector', SelectKBest(f_classif, k=optimal_k)),
    ('classifier', LogisticRegression(optimal_params))
])
```

### 优化流程
1. **数据预处理** → 缺失值处理、类型转换
2. **特征工程** → 创建高级组合特征
3. **随机搜索** → 大范围参数空间探索
4. **精细调优** → 围绕最佳参数精细搜索
5. **性能评估** → 多指标综合评估
6. **结果分析** → 特征重要性和可视化

## 🎯 使用示例

```python
from logistic_regression_optimizer import LogisticRegressionOptimizer

# 创建优化器
optimizer = LogisticRegressionOptimizer()

# 运行完整优化流程
results = optimizer.run_optimization(
    file_path="data.csv",
    test_size=0.2,      # 测试集比例
    cv_folds=5,         # 交叉验证折数
    n_iter=100          # 随机搜索迭代次数
)

# 检查是否达到目标
if results['comprehensive_performance'] >= 0.90:
    print("🎉 目标达成！")
```

## ⚠️ 注意事项

1. **数据质量**: 确保CSV文件包含所有22个特征列
2. **计算资源**: 超参数优化可能需要较长时间
3. **内存使用**: 大数据集可能需要足够内存
4. **随机种子**: 设置了随机种子确保结果可重现

## 🆘 故障排除

### 常见问题

**Q: 性能未达到90%怎么办？**
A: 查看生成的报告中的优化建议，考虑增加样本、改进特征工程或使用集成方法。

**Q: 运行时间太长？**
A: 减少`n_iter`参数或使用更小的数据集进行初步测试。

**Q: 内存不足？**
A: 减少特征数量或使用数据采样。

**Q: 导入错误？**
A: 确保安装了所有依赖包：`pip install pandas numpy scikit-learn matplotlib seaborn`
