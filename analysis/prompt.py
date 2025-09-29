class AnalysisPrompt:

    Analysis = """

# 任务：请你分析A评论和B评论各自的语言特点有哪些？

# 内容要求：
1. 从语言特征角度来分析，不要涉及具体内容细节。
2. 请你从尽可能多的维度来进行分析，聚焦于A和B评论有所不同的维度。

# 格式要求：
- 两个评论的特点分别用XML标签进行包裹
案例：

<A_comment>
A评论的特点
</A_comment>

<B_comment>
A评论的特点
</B_comment>

# A评论：
{comment_A}

# B评论：
{comment_B}


请你直接输出内容：
"""


class FeatureExtractorPrompt:

    FeatureExtractor = """

# 任务：这里有评论1-评论10的语言特征，请你基于以下多种对于评论的语言特征的描述，来总结这些评论语言特征的共同点。

# 要求：
 1. 请可能用分维度结构化的方式来整理，直接输出分析内容。
 2. 只提取评论1-评论10中都普遍存在的特点，矛盾性的特点不要提取。

{features}

"""

