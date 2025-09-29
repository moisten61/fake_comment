"""
最终训练脚本 - 使用全量数据，RoBERTa模型
"""
import os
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

def final_train():
    """最终训练流程"""
    log("🚀 Starting Final Training - Full Data + RoBERTa")
    
    # 环境检查
    log("🔍 Environment Check:")
    log(f"   Python version: {sys.version}")
    log(f"   PyTorch version: {torch.__version__}")
    log(f"   Current working directory: {os.getcwd()}")
    log(f"   Script directory: {os.path.dirname(os.path.abspath(__file__))}")
    log(f"   Python path: {sys.path[:3]}...")  # 只显示前3个路径
    
    # 检查必要文件是否存在
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_file = os.path.join(script_dir, 'model.py')
    trainer_file = os.path.join(script_dir, 'trainer.py')
    log(f"   model.py exists: {os.path.exists(model_file)}")
    log(f"   trainer.py exists: {os.path.exists(trainer_file)}")
    
    try:
        # 导入模块
        log("📦 Importing modules...")
        
        # 逐个导入并测试
        log("   Importing TextTabularFusionModel...")
        try:
            from model import TextTabularFusionModel
            log("   ✅ TextTabularFusionModel imported")
        except Exception as e:
            log(f"   ❌ Failed to import TextTabularFusionModel: {e}")
            raise
            
        log("   Importing create_tokenizer...")
        try:
            from model import create_tokenizer
            log("   ✅ create_tokenizer imported")
        except Exception as e:
            log(f"   ❌ Failed to import create_tokenizer: {e}")
            raise
            
        log("   Importing FakeReviewDataset...")
        try:
            from trainer import FakeReviewDataset
            log("   ✅ FakeReviewDataset imported")
        except Exception as e:
            log(f"   ❌ Failed to import FakeReviewDataset: {e}")
            raise
            
        log("✅ All modules imported successfully")
        
        # 配置
        device = torch.device('cpu')
        config = {
            'model_name': 'roberta-base',
            'max_length': 256,
            'batch_size': 4,
            'num_epochs': 4,
            'learning_rate': 1e-5,
            'weight_decay': 0.01
        }
        
        log(f"⚙️ Configuration: {config}")
        log(f"   Device: {device}")
        
        # 加载数据
        log("📊 Loading dataset...")
        data_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/processed_data/processed_data.csv"
        df = pd.read_csv(data_path)
        
        # 使用更多数据：4个fold训练，1个fold验证
        train_data = df[df['fold'].isin([1, 2, 3, 4])].reset_index(drop=True)  # 640个样本
        val_data = df[df['fold'] == 0].reset_index(drop=True)                   # 160个样本
        
        log(f"✅ Data loaded:")
        log(f"   Total: {len(df)} samples")
        log(f"   Train: {len(train_data)} samples (pos: {train_data['label'].sum()}, neg: {len(train_data)-train_data['label'].sum()})")
        log(f"   Val: {len(val_data)} samples (pos: {val_data['label'].sum()}, neg: {len(val_data)-val_data['label'].sum()})")
        
        # 创建tokenizer
        log("🔤 Creating tokenizer...")
        tokenizer = create_tokenizer(config['model_name'])
        log("✅ Tokenizer created")
        
        # 创建模型
        log("🤖 Creating model...")
        model = TextTabularFusionModel(
            model_name=config['model_name'],
            n_tabular_features=22,
            tabular_hidden_dim=128,
            tabular_output_dim=64,
            fusion_hidden_dim=512,
            dropout=0.1
        ).to(device)
        
        param_count = sum(p.numel() for p in model.parameters())
        log(f"✅ Model created: {param_count:,} parameters")
        
        # 创建数据加载器
        log("📋 Creating data loaders...")
        train_dataset = FakeReviewDataset(train_data, tokenizer, config['max_length'])
        val_dataset = FakeReviewDataset(val_data, tokenizer, config['max_length'])
        
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
        
        log(f"✅ Data loaders: train_batches={len(train_loader)}, val_batches={len(val_loader)}")
        
        # 优化器
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        criterion = nn.BCEWithLogitsLoss()
        
        log("🔧 Training setup completed")
        
        # 训练循环
        log("\n📚 Starting training loop...")
        best_f1 = 0
        best_model_state = None
        training_history = []
        
        for epoch in range(config['num_epochs']):
            epoch_start = datetime.now()
            log(f"\n--- Epoch {epoch + 1}/{config['num_epochs']} ---")
            
            # 训练阶段
            model.train()
            train_loss = 0
            train_batches = 0
            
            for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} Training")):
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
                
                train_loss += loss.item()
                train_batches += 1
                
                # 每50个batch打印一次进度
                if (batch_idx + 1) % 50 == 0:
                    log(f"   Batch {batch_idx + 1}/{len(train_loader)}: loss = {loss.item():.4f}")
            
            avg_train_loss = train_loss / train_batches
            
            # 验证阶段
            model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} Validation"):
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
            best_threshold = 0.5
            best_f1_epoch = 0
            
            for threshold in np.arange(0.1, 0.9, 0.02):
                y_pred = (all_preds > threshold).astype(int)
                f1 = f1_score(all_labels, y_pred, zero_division=0)
                if f1 > best_f1_epoch:
                    best_f1_epoch = f1
                    best_threshold = threshold
            
            # 计算其他指标
            final_preds = (all_preds > best_threshold).astype(int)
            accuracy = accuracy_score(all_labels, final_preds)
            
            epoch_time = (datetime.now() - epoch_start).total_seconds()
            
            # 记录训练历史
            epoch_result = {
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'f1_score': best_f1_epoch,
                'accuracy': accuracy,
                'threshold': best_threshold,
                'time': epoch_time
            }
            training_history.append(epoch_result)
            
            log(f"Epoch {epoch + 1} Results:")
            log(f"   Train Loss: {avg_train_loss:.4f}")
            log(f"   Val Loss: {avg_val_loss:.4f}")
            log(f"   F1 Score: {best_f1_epoch:.4f} (threshold: {best_threshold:.3f})")
            log(f"   Accuracy: {accuracy:.4f}")
            log(f"   Time: {epoch_time:.1f}s")
            
            # 保存最佳模型
            if best_f1_epoch > best_f1:
                best_f1 = best_f1_epoch
                best_model_state = model.state_dict().copy()
                best_threshold_final = best_threshold
                best_accuracy_final = accuracy
                log(f"   🎯 New best F1! Saved model.")
        
        log("\n✅ Training completed!")
        
        # 最终评估
        log("\n📊 Final Evaluation...")
        model.load_state_dict(best_model_state)
        model.eval()
        
        # 在验证集上的详细评估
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
        final_binary_preds = (final_preds > best_threshold_final).astype(int)
        
        # 详细报告
        final_f1 = f1_score(final_labels, final_binary_preds)
        final_accuracy = accuracy_score(final_labels, final_binary_preds)
        
        log(f"\n🎯 FINAL RESULTS:")
        log(f"   Model: {config['model_name']}")
        log(f"   Training samples: {len(train_data)}")
        log(f"   Validation samples: {len(val_data)}")
        log(f"   Best F1 Score: {final_f1:.4f}")
        log(f"   Best Accuracy: {final_accuracy:.4f}")
        log(f"   Optimal Threshold: {best_threshold_final:.3f}")
        log(f"   Model Parameters: {param_count:,}")
        
        # 分类报告
        report = classification_report(final_labels, final_binary_preds, target_names=['Real', 'Fake'], digits=4)
        log(f"\n📋 Classification Report:")
        for line in report.split('\n'):
            if line.strip():
                log(f"   {line}")
        
        # 预测分布分析
        log(f"\n📊 Prediction Analysis:")
        log(f"   True Positives: {((final_labels == 1) & (final_binary_preds == 1)).sum()}")
        log(f"   True Negatives: {((final_labels == 0) & (final_binary_preds == 0)).sum()}")
        log(f"   False Positives: {((final_labels == 0) & (final_binary_preds == 1)).sum()}")
        log(f"   False Negatives: {((final_labels == 1) & (final_binary_preds == 0)).sum()}")
        
        # 保存模型
        model_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/final_model.pth"
        torch.save({
            'model_state_dict': best_model_state,
            'config': config,
            'threshold': best_threshold_final,
            'f1_score': final_f1,
            'accuracy': final_accuracy,
            'training_history': training_history,
            'training_samples': len(train_data),
            'validation_samples': len(val_data),
            'model_parameters': param_count
        }, model_path)
        
        log(f"\n💾 Model saved to: {model_path}")
        
        return {
            'f1_score': final_f1,
            'accuracy': final_accuracy,
            'threshold': best_threshold_final,
            'model_path': model_path,
            'training_history': training_history
        }
        
    except Exception as e:
        log(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = final_train()
    
    if results:
        log("\n🎉 Final training completed successfully!")
        
        # 性能对比
        log(f"\n📈 Performance Summary:")
        log(f"   Final F1 Score: {results['f1_score']:.4f}")
        log(f"   Final Accuracy: {results['accuracy']:.4f}")
        log(f"   Optimal Threshold: {results['threshold']:.3f}")
        
        if len(results['training_history']) > 0:
            log(f"\n📊 Training Progress:")
            for epoch_data in results['training_history']:
                log(f"   Epoch {epoch_data['epoch']}: F1={epoch_data['f1_score']:.4f}, "
                    f"Acc={epoch_data['accuracy']:.4f}, Loss={epoch_data['val_loss']:.4f}")
        
        log(f"\n🎯 This model is ready for deployment!")
    else:
        log("\n❌ Training failed. Please check the error messages above.")

