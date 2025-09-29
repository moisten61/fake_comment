# 所有可选模型及其参数配置

# 可供选择的模型列表
AVAILABLE_MODELS = {
    "gemini-2.5-pro": {
        "name": "google/gemini-2.5-pro",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Google Gemini 2.5 Pro - 强大的推理能力"
    },
    "gemini-2.5-flash": {
        "name": "google/gemini-2.5-flash",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Google Gemini 2.5 Flash - 快速响应"
    },
    "deepseek-chat": {
        "name": "deepseek/deepseek-chat-v3.1",
        "max_tokens": 8192,
        "temperature": 0.8,
        "top_p": 0.95,
        "description": "DeepSeek Chat v3.1 - 中文优化"
    },
    "claude-sonnet-4": {
        "name": "anthropic/claude-sonnet-4",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Claude Sonnet 4 - 高质量文本生成"
    },
    "sonoma-sky-alpha":{
        "name": "openrouter/sonoma-sky-alpha",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Claude Sonnet 4 - 高质量文本生成"
    },
        "longcat-flash-chat":{
        "name": "meituan/longcat-flash-chat",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Claude Sonnet 4 - 高质量文本生成"
        
    
    },        
        "gpt-5-chat":{
        "name": "openai/gpt-5-chat",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Claude Sonnet 4 - 高质量文本生成"
    },
            "qwen3-235b":{
        "name": "qwen/qwen3-235b-a22b-2507",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Claude Sonnet 4 - 高质量文本生成"
    },
            "gpt-4o-mini":{
        "name": "openai/gpt-4o-mini",
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.9,
        "description": "Claude Sonnet 4 - 高质量文本生成"
    }
}

# 默认模型配置
DEFAULT_MODEL = "gpt-5-chat"



# API配置
API_CONFIG = {
    "base_url": "https://openrouter.ai/api/v1",
    "api_key": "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",
    "headers": {
        "HTTP-Referer": "https://tansgame.local",
        "X-Title": "TansGame - AI Story Game"
    }
}
