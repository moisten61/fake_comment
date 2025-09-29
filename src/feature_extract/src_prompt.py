class FeatureEngineerPrompt:
    FeatureEngineer = """

    # 任务：请你按照要求对这条评论进行分析与判别

    # 要求：
    1. 请你判断以下内容：如果是，则输出True，反之输出False
    评论是否运用故事化描述 - if_story
    评论是否详细描写体验过程 - if_process
    评论中的推荐意见的融入是否自然 - if_recommend_natural
    评论是否口语化 - if_oral
    评论语言是否灵活 - if_natural
    评论是否频繁使用长短句交错 - if_short_long
    评论是否注重个人感受 - if_personal
    评论者是否更像“分享经历的朋友” - if_friend
    评论是否同时涉及优缺点 - if_both_sides
    评论是否带有犹豫不决的态度 - if_hesitant
    评论是否包含大量具体细节（时间、地点、价格、人员互动等） - if_details
    评论是否有语法错误 - if_grammar_error
    评论是否有主观色彩 - if_subjective
    评论是否有逻辑跳跃 - if_logical_jump

    ----
    评论语言是否结构工整 - if_structured
    评论语言是否逻辑清晰 - if_logical
    评论情感是否非常强烈 - if_emotional
    评论表达是否简明 - if_brief
    评论是否带有劝诱推广意图 - if_promote
    评论是否过于正面 - if_too_positive
    评论是否频繁使用并列短句 - if_parallel_short
    评论是否有明显的劝说语气 - if_persuasive
    
    # 输出格式，通过json输出

    格式案例：
    {{
        "if_story" : "",
        "if_process": "",
        "if_recommend_natural": "",
        "if_oral": "",
        "if_natural": "",
        "if_short_long": "",
        "if_personal": "",
        "if_friend": "",
        "if_both_sides": "",
        "if_hesitant": "",
        "if_details": "",
        "if_grammar_error": "",
        "if_subjective": "",
        "if_logical_jump": "",
        "if_structured": "",
        "if_logical": "",
        "if_emotional": "",
        "if_brief": "",
        "if_promote": "",
        "if_too_positive": "",
        "if_parallel_short": "",
        "if_persuasive": ""
    
    }}

    评论内容:

    {comment}

    请你直接输出json
    """
    Origin = """
            # 任务：请你按照要求对这条评论进行分析与判别

    # 要求：
    1. 请你判断以下内容：如果是，则输出True，反之输出False
    评论是否运用故事化描述 - if_story
    评论是否注重体验过程 - if_process
    评论中的推荐意见的融入是否自然 - if_recommend_natural
    评论是否口语化 - if_oral
    评论语言是否灵活 - if_natural
    评论是否长短句交错 - if_short_long
    评论是否注重个人感受 - if_personal
    评论者是否更像“分享经历的朋友” - if_friend
    评论是否同时涉及优缺点 - if_both_sides
    评论是否带有犹豫不决的态度 - if_hesitant
    评论中具体细节多不多（时间、地点、价格、人员互动等） - if_details
    评论是否有语法错误 - if_grammar_error
    评论是否有主观色彩 - if_subjective
    评论是否有逻辑跳跃 - if_logical_jump

    ----
    评论语言是否结构工整 - if_structured
    评论语言是否逻辑清晰 - if_logical
    评论情感是否强烈 - if_emotional
    评论表达是否简明 - if_brief
    评论是否带有劝诱推广意图 - if_promote
    评论是否过于正面 - if_too_positive
    评论是否使用并列短句 - if_parallel_short
    评论是否有劝说语气 - if_persuasive
    
    # 输出格式，通过json输出

    格式案例：
    {{
        "if_story" : "",
        "if_process": "",
        "if_recommend_natural": "",
        "if_oral": "",
        "if_natural": "",
        "if_short_long": "",
        "if_personal": "",
        "if_friend": "",
        "if_both_sides": "",
        "if_hesitant": "",
        "if_details": "",
        "if_grammar_error": "",
        "if_subjective": "",
        "if_logical_jump": "",
        "if_structured": "",
        "if_logical": "",
        "if_emotional": "",
        "if_brief": "",
        "if_promote": "",
        "if_too_positive": "",
        "if_parallel_short": "",
        "if_persuasive": ""
    
    }}

    评论内容:

    {comment}

    请你直接输出json
        """