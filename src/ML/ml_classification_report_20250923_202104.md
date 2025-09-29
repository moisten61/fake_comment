# AI虚假评论检测 - 机器学习分类报告

生成时间: 2025-09-23 20:21:04

## 数据集信息

- 总样本数: 200
- 特征维度: 22
- 真实评论: 100 个
- 虚假评论: 100 个

## 使用的特征

1. if_story
2. if_process
3. if_recommend_natural
4. if_oral
5. if_natural
6. if_short_long
7. if_personal
8. if_friend
9. if_both_sides
10. if_hesitant
11. if_details
12. if_grammar_error
13. if_subjective
14. if_logical_jump
15. if_structured
16. if_logical
17. if_emotional
18. if_brief
19. if_promote
20. if_too_positive
21. if_parallel_short
22. if_persuasive

## 模型性能对比

| 模型 | 准确率 | 精确率 | 召回率 | F1分数 | AUC | 交叉验证 |
|------|--------|--------|--------|--------|-----|----------|
| 逻辑回归 | 0.8000 | 0.7308 | 0.9500 | 0.8261 | 0.8200 | 0.6937±0.0234 |
| 决策树 | 0.7750 | 0.7037 | 0.9500 | 0.8085 | 0.7412 | 0.6625±0.0538 |
| 线性判别分析 | 0.7750 | 0.7037 | 0.9500 | 0.8085 | 0.8850 | 0.6937±0.0234 |
| 支持向量机 | 0.7250 | 0.6667 | 0.9000 | 0.7660 | 0.8825 | 0.6687±0.0319 |
| 朴素贝叶斯 | 0.5250 | 0.6667 | 0.1000 | 0.1739 | 0.7600 | 0.5125±0.0250 |

## 最佳模型: 逻辑回归

- 准确率: 0.8000
- 精确率: 0.7308
- 召回率: 0.9500
- F1分数: 0.8261
- AUC: 0.8200

## 详细分类报告

### 逻辑回归

```
              precision    recall  f1-score   support

        真实评论       0.93      0.65      0.76        20
        虚假评论       0.73      0.95      0.83        20

    accuracy                           0.80        40
   macro avg       0.83      0.80      0.80        40
weighted avg       0.83      0.80      0.80        40

```

### 朴素贝叶斯

```
              precision    recall  f1-score   support

        真实评论       0.51      0.95      0.67        20
        虚假评论       0.67      0.10      0.17        20

    accuracy                           0.53        40
   macro avg       0.59      0.53      0.42        40
weighted avg       0.59      0.53      0.42        40

```

### 决策树

```
              precision    recall  f1-score   support

        真实评论       0.92      0.60      0.73        20
        虚假评论       0.70      0.95      0.81        20

    accuracy                           0.78        40
   macro avg       0.81      0.77      0.77        40
weighted avg       0.81      0.78      0.77        40

```

### 支持向量机

```
              precision    recall  f1-score   support

        真实评论       0.85      0.55      0.67        20
        虚假评论       0.67      0.90      0.77        20

    accuracy                           0.73        40
   macro avg       0.76      0.73      0.72        40
weighted avg       0.76      0.72      0.72        40

```

### 线性判别分析

```
              precision    recall  f1-score   support

        真实评论       0.92      0.60      0.73        20
        虚假评论       0.70      0.95      0.81        20

    accuracy                           0.78        40
   macro avg       0.81      0.77      0.77        40
weighted avg       0.81      0.78      0.77        40

```

