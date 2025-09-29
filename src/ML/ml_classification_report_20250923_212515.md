# AI虚假评论检测 - 机器学习分类报告

生成时间: 2025-09-23 21:25:15

## 数据集信息

- 总样本数: 800
- 特征维度: 22
- 真实评论: 400 个
- 虚假评论: 400 个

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
| 逻辑回归 | 0.7688 | 0.7654 | 0.7750 | 0.7702 | 0.8327 | 0.7516±0.0306 |
| 线性判别分析 | 0.7688 | 0.7590 | 0.7875 | 0.7730 | 0.8334 | 0.7594±0.0500 |
| 支持向量机 | 0.7625 | 0.7625 | 0.7625 | 0.7625 | 0.8198 | 0.7438±0.0522 |
| 决策树 | 0.7312 | 0.7176 | 0.7625 | 0.7394 | 0.7526 | 0.6859±0.0263 |
| 朴素贝叶斯 | 0.5938 | 0.8947 | 0.2125 | 0.3434 | 0.7713 | 0.5453±0.0187 |

## 最佳模型: 逻辑回归

- 准确率: 0.7688
- 精确率: 0.7654
- 召回率: 0.7750
- F1分数: 0.7702
- AUC: 0.8327

## 详细分类报告

### 逻辑回归

```
              precision    recall  f1-score   support

        真实评论       0.77      0.76      0.77        80
        虚假评论       0.77      0.78      0.77        80

    accuracy                           0.77       160
   macro avg       0.77      0.77      0.77       160
weighted avg       0.77      0.77      0.77       160

```

### 朴素贝叶斯

```
              precision    recall  f1-score   support

        真实评论       0.55      0.97      0.71        80
        虚假评论       0.89      0.21      0.34        80

    accuracy                           0.59       160
   macro avg       0.72      0.59      0.52       160
weighted avg       0.72      0.59      0.52       160

```

### 决策树

```
              precision    recall  f1-score   support

        真实评论       0.75      0.70      0.72        80
        虚假评论       0.72      0.76      0.74        80

    accuracy                           0.73       160
   macro avg       0.73      0.73      0.73       160
weighted avg       0.73      0.73      0.73       160

```

### 支持向量机

```
              precision    recall  f1-score   support

        真实评论       0.76      0.76      0.76        80
        虚假评论       0.76      0.76      0.76        80

    accuracy                           0.76       160
   macro avg       0.76      0.76      0.76       160
weighted avg       0.76      0.76      0.76       160

```

### 线性判别分析

```
              precision    recall  f1-score   support

        真实评论       0.78      0.75      0.76        80
        虚假评论       0.76      0.79      0.77        80

    accuracy                           0.77       160
   macro avg       0.77      0.77      0.77       160
weighted avg       0.77      0.77      0.77       160

```

