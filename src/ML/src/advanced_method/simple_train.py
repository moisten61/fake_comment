"""
简化版训练脚本 - 用于快速测试
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
import os
from pathlib import Path

from model import TextTabularFusionModel, ModelConfig, create_tokenizer
from trainer import FakeReviewDataset

def simple_train():
    """
    简化的训练流程 - 只训练一个fold，用于快速测试
    """
    print("🚀 Starting Simple Training Test")
    
    # 配置
    config = ModelConfig(
        model_name="distilbert-base-uncased",  # 使用更小的模型
        max_length=128,  # 减少序列长度
        batch_size=4,    # 减少批大小
        num_epochs=1,    # 只训练1个epoch
        learning_rate=2e-5,
        fusion_lr=2e-4
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载数据
    data_path = "processed_data/processed_data.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded data: {df.shape}")
    
    # 使用第一个fold作为测试
    train_df = df[df['fold'] != 0].head(100).reset_index(drop=True)  # 只用100个样本
    val_df = df[df['fold'] == 0].head(20).reset_index(drop=True)     # 只用20个样本
    
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    
    # 创建tokenizer和模型
    tokenizer = create_tokenizer(config.model_name)
    model = TextTabularFusionModel(
        model_name=config.model_name,
        n_tabular_features=config.n_tabular_features,
        tabular_hidden_dim=config.tabular_hidden_dim,
        tabular_output_dim=config.tabular_output_dim,
        fusion_hidden_dim=config.fusion_hidden_dim,
        dropout=config.dropout
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建数据加载器
    train_dataset = FakeReviewDataset(train_df, tokenizer, config.max_length)
    val_dataset = FakeReviewDataset(val_df, tokenizer, config.max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    
    # 优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    
    criterion = nn.BCEWithLogitsLoss()
    
    # 训练循环
    print("\n📚 Starting Training...")
    model.train()
    
    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        
        total_loss = 0
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, batch in enumerate(progress_bar):
            # 移动到设备
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, features)
            loss = criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # 每10个batch打印一次
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}: loss = {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        print(f"Average training loss: {avg_loss:.4f}")
    
    # 验证
    print("\n📊 Validation...")
    model.eval()
    val_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask, features)
            loss = criterion(logits, labels)
            
            val_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    
    avg_val_loss = val_loss / len(val_loader)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 寻找最佳阈值
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in np.arange(0.1, 0.9, 0.01):
        y_pred = (all_preds > threshold).astype(int)
        f1 = f1_score(all_labels, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    # 最终评估
    final_preds = (all_preds > best_threshold).astype(int)
    final_acc = accuracy_score(all_labels, final_preds)
    
    print(f"\n✅ Training completed!")
    print(f"   Validation Loss: {avg_val_loss:.4f}")
    print(f"   Best F1: {best_f1:.4f}")
    print(f"   Best Threshold: {best_threshold:.3f}")
    print(f"   Accuracy: {final_acc:.4f}")
    
    # 保存模型
    output_dir = Path("simple_model_output")
    output_dir.mkdir(exist_ok=True)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config.to_dict(),
        'threshold': best_threshold,
        'f1_score': best_f1,
        'accuracy': final_acc
    }, output_dir / 'simple_model.pth')
    
    print(f"📁 Model saved to {output_dir}/simple_model.pth")
    
    return {
        'f1_score': best_f1,
        'threshold': best_threshold,
        'accuracy': final_acc
    }

if __name__ == "__main__":
    try:
        results = simple_train()
        print(f"\n🎉 Simple training test successful!")
        print(f"   Results: {results}")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
