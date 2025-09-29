"""
改进的训练脚本 - 使用全量数据但简化流程
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, classification_report
from tqdm import tqdm
import sys
from datetime import datetime

# 添加路径
sys.path.append('/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method')

def log(msg):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")
    sys.stdout.flush()

def improved_train():
    """改进的训练流程 - 使用全量数据"""
    log("🚀 Starting Improved Training with Full Data")
    
    try:
        # 1. 导入和配置
        log("📦 Importing modules...")
        from model import TextTabularFusionModel, create_tokenizer
        from trainer import FakeReviewDataset
        
        # 使用更强的配置
        config = {
            'model_name': 'roberta-base',
            'max_length': 256,
            'batch_size': 4,
            'num_epochs': 3,
            'learning_rate': 1e-5,
            'weight_decay': 0.01
        }
        
        device = torch.device('cpu')
        log(f"✅ Configuration: {config}")
        log(f"   Device: {device}")
        
        # 2. 加载全量数据
        log("📊 Loading full dataset...")
        data_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/processed_data/processed_data.csv"
        df = pd.read_csv(data_path)
        
        log(f"✅ Full data loaded: {df.shape}")
        log(f"   Label distribution: {df['label'].value_counts().to_dict()}")
        log(f"   Text length: mean={df['text'].str.len().mean():.1f}, max={df['text'].str.len().max()}")
        
        # 使用更多数据进行训练
        train_data = df[df['fold'].isin([1, 2, 3, 4])].reset_index(drop=True)  # 4个fold作为训练
        val_data = df[df['fold'] == 0].reset_index(drop=True)                   # 1个fold作为验证
        
        log(f"✅ Data split: train={len(train_data)}, val={len(val_data)}")
        log(f"   Train positive ratio: {train_data['label'].mean():.3f}")
        log(f"   Val positive ratio: {val_data['label'].mean():.3f}")
        
        # 3. 创建tokenizer和模型
        log("🔤 Creating tokenizer...")
        tokenizer = create_tokenizer(config['model_name'])
        
        log("🤖 Creating model...")
        model = TextTabularFusionModel(
            model_name=config['model_name'],
            n_tabular_features=22,
            tabular_hidden_dim=128,
            tabular_output_dim=64,
            fusion_hidden_dim=512,
            dropout=0.1
        ).to(device)
        
        log(f"✅ Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # 4. 创建数据加载器
        log("📋 Creating data loaders...")
        train_dataset = FakeReviewDataset(train_data, tokenizer, config['max_length'])
        val_dataset = FakeReviewDataset(val_data, tokenizer, config['max_length'])
        
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
        
        log(f"✅ Data loaders created: train_batches={len(train_loader)}, val_batches={len(val_loader)}")
        
        # 5. 设置训练
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        criterion = nn.BCEWithLogitsLoss()
        
        log("🔧 Training setup completed")
        
        # 6. 训练循环
        log("📚 Starting training...")
        
        best_f1 = 0
        best_model_state = None
        
        for epoch in range(config['num_epochs']):
            log(f"\n--- Epoch {epoch + 1}/{config['num_epochs']} ---")
            
            # 训练
            model.train()
            total_loss = 0
            num_batches = 0
            
            train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} Training")
            for batch in train_bar:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                features = batch['features'].to(device)
                labels = batch['label'].to(device)
                
                optimizer.zero_grad()
                logits = model(input_ids, attention_mask, features)
                loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                train_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = total_loss / num_batches
            log(f"Training Loss: {avg_train_loss:.4f}")
            
            # 验证
            model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} Validation")
                for batch in val_bar:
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
            best_f1_epoch = 0
            best_threshold = 0.5
            
            for threshold in np.arange(0.1, 0.9, 0.01):
                y_pred = (all_preds > threshold).astype(int)
                f1 = f1_score(all_labels, y_pred, zero_division=0)
                if f1 > best_f1_epoch:
                    best_f1_epoch = f1
                    best_threshold = threshold
            
            # 计算准确率
            final_preds = (all_preds > best_threshold).astype(int)
            accuracy = accuracy_score(all_labels, final_preds)
            
            log(f"Validation Loss: {avg_val_loss:.4f}")
            log(f"F1 Score: {best_f1_epoch:.4f} (threshold: {best_threshold:.3f})")
            log(f"Accuracy: {accuracy:.4f}")
            
            # 保存最佳模型
            if best_f1_epoch > best_f1:
                best_f1 = best_f1_epoch
                best_model_state = model.state_dict().copy()
                best_threshold_final = best_threshold
                best_accuracy = accuracy
        
        log("✅ Training completed!")
        
        # 7. 最终评估
        log("\n📊 Final Evaluation...")
        
        model.load_state_dict(best_model_state)
        model.eval()
        
        # 在验证集上的最终预测
        final_preds = []
        final_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                features = batch['features'].to(device)
                labels = batch['label'].to(device)
                
                logits = model(input_ids, attention_mask, features)
                probs = torch.sigmoid(logits).cpu().numpy()
                final_preds.extend(probs)
                final_labels.extend(labels.cpu().numpy())
        
        final_preds = np.array(final_preds)
        final_labels = np.array(final_labels)
        
        # 应用最佳阈值
        final_binary_preds = (final_preds > best_threshold_final).astype(int)
        
        # 详细评估
        final_f1 = f1_score(final_labels, final_binary_preds)
        final_accuracy = accuracy_score(final_labels, final_binary_preds)
        
        log(f"🎯 FINAL RESULTS:")
        log(f"   F1 Score: {final_f1:.4f}")
        log(f"   Accuracy: {final_accuracy:.4f}")
        log(f"   Best Threshold: {best_threshold_final:.3f}")
        log(f"   Training samples: {len(train_data)}")
        log(f"   Validation samples: {len(val_data)}")
        
        # 分类报告
        report = classification_report(final_labels, final_binary_preds, target_names=['Real', 'Fake'])
        log(f"\nClassification Report:")
        for line in report.split('\n'):
            if line.strip():
                log(f"   {line}")
        
        # 保存模型
        model_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/improved_model.pth"
        torch.save({
            'model_state_dict': best_model_state,
            'config': config,
            'threshold': best_threshold_final,
            'f1_score': final_f1,
            'accuracy': final_accuracy,
            'training_samples': len(train_data),
            'validation_samples': len(val_data)
        }, model_path)
        
        log(f"💾 Model saved to: {model_path}")
        
        return {
            'f1_score': final_f1,
            'accuracy': final_accuracy,
            'threshold': best_threshold_final,
            'model_path': model_path,
            'train_samples': len(train_data),
            'val_samples': len(val_data)
        }
        
    except Exception as e:
        log(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = improved_train()
    
    if results:
        log("🎉 Improved training completed successfully!")
        log(f"Final results: {results}")
        
        # 对比之前的结果
        log(f"\n📈 Performance Comparison:")
        log(f"   Previous (small data): F1=0.63, Acc=76.67%")
        log(f"   Current (full data):   F1={results['f1_score']:.2f}, Acc={results['accuracy']*100:.2f}%")
        log(f"   Improvement: F1={results['f1_score']-0.63:+.2f}, Acc={results['accuracy']*100-76.67:+.1f}%")
    else:
        log("❌ Improved training failed!")



