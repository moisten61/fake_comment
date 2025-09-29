"""
模型架构定义
实现文本编码器 + 结构化特征融合的分类模型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, AutoConfig
from typing import Dict, Any, Optional

class TabularMLP(nn.Module):
    """
    处理结构化特征的MLP
    """
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.layers(x)

class FusionClassifier(nn.Module):
    """
    融合分类头
    """
    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.classifier(x).squeeze(-1)

class TextTabularFusionModel(nn.Module):
    """
    文本+结构化特征融合模型
    """
    def __init__(
        self,
        model_name: str = "roberta-base",
        n_tabular_features: int = 22,
        tabular_hidden_dim: int = 128,
        tabular_output_dim: int = 64,
        fusion_hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        self.model_name = model_name
        self.n_tabular_features = n_tabular_features
        
        # 文本编码器
        self.text_encoder = AutoModel.from_pretrained(model_name)
        self.text_hidden_size = self.text_encoder.config.hidden_size
        
        if freeze_backbone:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
        
        # 结构化特征处理
        self.tabular_mlp = TabularMLP(
            input_dim=n_tabular_features,
            hidden_dim=tabular_hidden_dim,
            output_dim=tabular_output_dim,
            dropout=dropout
        )
        
        # 融合分类头
        fusion_input_dim = self.text_hidden_size + tabular_output_dim
        self.fusion_classifier = FusionClassifier(
            input_dim=fusion_input_dim,
            hidden_dim=fusion_hidden_dim,
            dropout=dropout
        )
        
        # 用于记录维度信息
        self.fusion_input_dim = fusion_input_dim
        
    def forward(self, input_ids, attention_mask, tabular_features):
        """
        前向传播
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            tabular_features: [batch_size, n_tabular_features]
        
        Returns:
            logits: [batch_size]
        """
        # 文本编码
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # 获取[CLS]表示
        cls_representation = text_outputs.last_hidden_state[:, 0]  # [batch_size, hidden_size]
        
        # 结构化特征处理
        tabular_representation = self.tabular_mlp(tabular_features)  # [batch_size, tabular_output_dim]
        
        # 特征融合
        fused_features = torch.cat([cls_representation, tabular_representation], dim=-1)
        
        # 分类
        logits = self.fusion_classifier(fused_features)
        
        return logits
    
    def get_representations(self, input_ids, attention_mask, tabular_features):
        """
        获取中间表示（用于分析）
        """
        with torch.no_grad():
            text_outputs = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            cls_representation = text_outputs.last_hidden_state[:, 0]
            tabular_representation = self.tabular_mlp(tabular_features)
            fused_features = torch.cat([cls_representation, tabular_representation], dim=-1)
            
        return {
            'text_representation': cls_representation,
            'tabular_representation': tabular_representation,
            'fused_representation': fused_features
        }

class ModelConfig:
    """
    模型配置类
    """
    def __init__(self, **kwargs):
        # 默认配置
        self.model_name = "roberta-base"
        self.n_tabular_features = 22
        self.tabular_hidden_dim = 128
        self.tabular_output_dim = 64
        self.fusion_hidden_dim = 512
        self.dropout = 0.1
        self.freeze_backbone = False
        
        # 训练配置
        self.max_length = 256
        self.batch_size = 8
        self.learning_rate = 1e-5
        self.fusion_lr = 1e-4
        self.weight_decay = 0.01
        self.num_epochs = 5
        self.warmup_ratio = 0.05
        
        # 更新配置
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

def create_model(config: ModelConfig):
    """
    创建模型实例
    """
    model = TextTabularFusionModel(
        model_name=config.model_name,
        n_tabular_features=config.n_tabular_features,
        tabular_hidden_dim=config.tabular_hidden_dim,
        tabular_output_dim=config.tabular_output_dim,
        fusion_hidden_dim=config.fusion_hidden_dim,
        dropout=config.dropout,
        freeze_backbone=config.freeze_backbone
    )
    
    return model

def create_tokenizer(model_name: str):
    """
    创建tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 如果没有pad_token，设置为eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer

def test_model():
    """
    测试模型是否能正常工作
    """
    config = ModelConfig()
    model = create_model(config)
    tokenizer = create_tokenizer(config.model_name)
    
    # 创建测试数据
    batch_size = 2
    text = ["This is a test sentence.", "Another test sentence for evaluation."]
    
    # Tokenize
    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=config.max_length,
        return_tensors="pt"
    )
    
    # 创建随机的结构化特征
    tabular_features = torch.randn(batch_size, config.n_tabular_features)
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=encoded['input_ids'],
            attention_mask=encoded['attention_mask'],
            tabular_features=tabular_features
        )
        probs = torch.sigmoid(logits)
    
    print(f"✅ Model test passed!")
    print(f"   Input shape: {encoded['input_ids'].shape}")
    print(f"   Tabular shape: {tabular_features.shape}")
    print(f"   Output logits: {logits.shape}")
    print(f"   Output probs: {probs}")
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")

if __name__ == "__main__":
    test_model()
