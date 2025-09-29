"""
完整训练流程 - 使用全量数据和完整的K折交叉验证
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import json
import os
from pathlib import Path
from datetime import datetime
import sys

# 添加路径
sys.path.append('/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method')

from model import TextTabularFusionModel, ModelConfig, create_tokenizer
from trainer import FakeReviewDataset

def log(msg):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")
    sys.stdout.flush()

class FullPipelineTrainer:
    def __init__(self, config, output_dir):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f"Using device: {self.device}")
        
        self.tokenizer = create_tokenizer(config.model_name)
        
    def find_best_threshold(self, y_true, y_probs):
        """寻找最佳F1阈值"""
        thresholds = np.arange(0.1, 0.901, 0.005)  # 更精细的搜索
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in thresholds:
            y_pred = (y_probs > threshold).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold, best_f1
    
    def evaluate_with_threshold(self, y_true, y_probs, threshold):
        """使用指定阈值评估"""
        y_pred = (y_probs > threshold).astype(int)
        
        return {
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'accuracy': accuracy_score(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        }
    
    def train_single_fold(self, fold, train_df, val_df):
        """训练单个fold"""
        log(f"\n{'='*60}")
        log(f"Training Fold {fold}")
        log(f"Train: {len(train_df)}, Val: {len(val_df)}")
        log(f"Train positive ratio: {train_df['label'].mean():.3f}")
        log(f"Val positive ratio: {val_df['label'].mean():.3f}")
        log(f"{'='*60}")
        
        # 创建模型
        model = TextTabularFusionModel(
            model_name=self.config.model_name,
            n_tabular_features=self.config.n_tabular_features,
            tabular_hidden_dim=self.config.tabular_hidden_dim,
            tabular_output_dim=self.config.tabular_output_dim,
            fusion_hidden_dim=self.config.fusion_hidden_dim,
            dropout=self.config.dropout
        ).to(self.device)
        
        log(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # 数据加载器
        train_dataset = FakeReviewDataset(train_df, self.tokenizer, self.config.max_length)
        val_dataset = FakeReviewDataset(val_df, self.tokenizer, self.config.max_length)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.batch_size, 
            shuffle=True,
            num_workers=0  # CPU训练时设为0
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config.batch_size, 
            shuffle=False,
            num_workers=0
        )
        
        # 分组参数：backbone使用较小学习率
        backbone_params = []
        fusion_params = []
        
        for name, param in model.named_parameters():
            if 'text_encoder' in name:
                backbone_params.append(param)
            else:
                fusion_params.append(param)
        
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': self.config.learning_rate},
            {'params': fusion_params, 'lr': self.config.fusion_lr}
        ], weight_decay=self.config.weight_decay)
        
        total_steps = len(train_loader) * self.config.num_epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        
        criterion = nn.BCEWithLogitsLoss()
        
        # 训练历史
        history = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_acc': []}
        best_f1 = 0
        best_model_state = None
        
        # 训练循环
        for epoch in range(self.config.num_epochs):
            log(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            
            # 训练
            model.train()
            total_loss = 0
            num_batches = 0
            
            train_bar = tqdm(train_loader, desc="Training", leave=False)
            for batch in train_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                features = batch['features'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                logits = model(input_ids, attention_mask, features)
                loss = criterion(logits, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                train_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = total_loss / num_batches
            
            # 验证
            model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                val_bar = tqdm(val_loader, desc="Validating", leave=False)
                for batch in val_bar:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    features = batch['features'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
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
            best_threshold, val_f1 = self.find_best_threshold(all_labels, all_preds)
            val_metrics = self.evaluate_with_threshold(all_labels, all_preds, best_threshold)
            
            # 记录历史
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_f1'].append(val_metrics['f1'])
            history['val_acc'].append(val_metrics['accuracy'])
            
            log(f"Train Loss: {avg_train_loss:.4f}")
            log(f"Val Loss: {avg_val_loss:.4f}")
            log(f"Val F1: {val_metrics['f1']:.4f} (threshold: {best_threshold:.3f})")
            log(f"Val Acc: {val_metrics['accuracy']:.4f}")
            
            # 保存最佳模型
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                best_model_state = model.state_dict().copy()
                best_threshold_final = best_threshold
                best_metrics = val_metrics.copy()
        
        # 保存fold结果
        fold_dir = self.output_dir / f'fold_{fold}'
        fold_dir.mkdir(exist_ok=True)
        
        # 保存最佳模型
        torch.save({
            'model_state_dict': best_model_state,
            'config': self.config.to_dict(),
            'threshold': best_threshold_final,
            'metrics': best_metrics,
            'history': history
        }, fold_dir / 'best_model.pth')
        
        # 获取OOF预测
        model.load_state_dict(best_model_state)
        model.eval()
        
        oof_preds = []
        oof_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                features = batch['features'].to(self.device)
                labels = batch['label'].to(self.device)
                
                logits = model(input_ids, attention_mask, features)
                probs = torch.sigmoid(logits).cpu().numpy()
                oof_preds.extend(probs)
                oof_labels.extend(labels.cpu().numpy())
        
        oof_preds = np.array(oof_preds)
        oof_labels = np.array(oof_labels)
        
        # 保存OOF预测
        np.save(fold_dir / 'oof_probs.npy', oof_preds)
        np.save(fold_dir / 'oof_labels.npy', oof_labels)
        
        # 保存结果
        results = {
            'fold': fold,
            'best_f1': best_f1,
            'best_threshold': best_threshold_final,
            'best_metrics': best_metrics,
            'history': history
        }
        
        with open(fold_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        log(f"\n✅ Fold {fold} completed!")
        log(f"   Best F1: {best_f1:.4f}")
        log(f"   Best Threshold: {best_threshold_final:.3f}")
        log(f"   Best Accuracy: {best_metrics['accuracy']:.4f}")
        
        return results
    
    def train_cross_validation(self, data_path):
        """执行完整的K折交叉验证"""
        log("🚀 Starting Full K-Fold Cross Validation Training")
        log(f"Output directory: {self.output_dir}")
        log(f"Configuration: {self.config.to_dict()}")
        
        # 加载数据
        df = pd.read_csv(data_path)
        log(f"Data loaded: {df.shape}")
        log(f"Label distribution: {df['label'].value_counts().to_dict()}")
        log(f"Text length stats: mean={df['text'].str.len().mean():.1f}, "
            f"median={df['text'].str.len().median():.1f}, "
            f"95th={df['text'].str.len().quantile(0.95):.1f}")
        
        all_results = []
        all_oof_probs = []
        all_oof_labels = []
        
        # 训练每个fold
        for fold in range(5):
            train_df = df[df['fold'] != fold].reset_index(drop=True)
            val_df = df[df['fold'] == fold].reset_index(drop=True)
            
            fold_results = self.train_single_fold(fold, train_df, val_df)
            all_results.append(fold_results)
            
            # 收集OOF预测
            fold_dir = self.output_dir / f'fold_{fold}'
            oof_probs = np.load(fold_dir / 'oof_probs.npy')
            oof_labels = np.load(fold_dir / 'oof_labels.npy')
            
            all_oof_probs.append(oof_probs)
            all_oof_labels.append(oof_labels)
        
        # 合并所有OOF预测
        all_oof_probs = np.concatenate(all_oof_probs)
        all_oof_labels = np.concatenate(all_oof_labels)
        
        # 保存完整OOF结果
        np.save(self.output_dir / 'oof_probs_all.npy', all_oof_probs)
        np.save(self.output_dir / 'oof_labels_all.npy', all_oof_labels)
        
        # 计算总体最佳阈值
        best_threshold_overall, best_f1_overall = self.find_best_threshold(all_oof_labels, all_oof_probs)
        overall_metrics = self.evaluate_with_threshold(all_oof_labels, all_oof_probs, best_threshold_overall)
        
        # 计算平均指标和标准差
        fold_f1s = [r['best_f1'] for r in all_results]
        fold_accs = [r['best_metrics']['accuracy'] for r in all_results]
        fold_thresholds = [r['best_threshold'] for r in all_results]
        
        avg_f1 = np.mean(fold_f1s)
        std_f1 = np.std(fold_f1s)
        avg_acc = np.mean(fold_accs)
        std_acc = np.std(fold_accs)
        avg_threshold = np.mean(fold_thresholds)
        
        # 保存总体结果
        summary = {
            'cross_validation_results': all_results,
            'average_f1': avg_f1,
            'std_f1': std_f1,
            'average_accuracy': avg_acc,
            'std_accuracy': std_acc,
            'average_threshold': avg_threshold,
            'overall_best_threshold': best_threshold_overall,
            'overall_best_f1': best_f1_overall,
            'overall_metrics': overall_metrics,
            'config': self.config.to_dict(),
            'timestamp': datetime.now().isoformat(),
            'individual_fold_results': [
                {
                    'fold': r['fold'],
                    'f1': r['best_f1'],
                    'accuracy': r['best_metrics']['accuracy'],
                    'threshold': r['best_threshold']
                }
                for r in all_results
            ]
        }
        
        with open(self.output_dir / 'cv_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        # 打印详细总结
        log(f"\n{'='*80}")
        log(f"FULL CROSS VALIDATION SUMMARY")
        log(f"{'='*80}")
        log(f"Model: {self.config.model_name}")
        log(f"Total samples: {len(df)}")
        log(f"Features: text + {self.config.n_tabular_features} tabular features")
        log(f"Max length: {self.config.max_length}")
        log(f"Epochs: {self.config.num_epochs}")
        log(f"Batch size: {self.config.batch_size}")
        log(f"")
        log(f"PERFORMANCE METRICS:")
        log(f"Average F1: {avg_f1:.4f} ± {std_f1:.4f}")
        log(f"Average Accuracy: {avg_acc:.4f} ± {std_acc:.4f}")
        log(f"Average Threshold: {avg_threshold:.3f}")
        log(f"")
        log(f"OVERALL (OOF) METRICS:")
        log(f"Overall F1: {best_f1_overall:.4f} (threshold: {best_threshold_overall:.3f})")
        log(f"Overall Accuracy: {overall_metrics['accuracy']:.4f}")
        log(f"")
        log(f"INDIVIDUAL FOLD RESULTS:")
        for i, result in enumerate(all_results):
            log(f"Fold {i}: F1={result['best_f1']:.4f}, "
                f"Acc={result['best_metrics']['accuracy']:.4f}, "
                f"Threshold={result['best_threshold']:.3f}")
        
        return summary

def main():
    """主函数"""
    log("🎯 Starting Full Pipeline Training")
    
    # 使用更强的配置
    config = ModelConfig(
        model_name="roberta-base",  # 使用RoBERTa而不是DistilBERT
        max_length=256,             # 更长的序列长度
        batch_size=4,               # 适中的批大小（CPU训练）
        num_epochs=5,               # 更多的训练轮数
        learning_rate=1e-5,         # backbone学习率
        fusion_lr=5e-5,             # fusion层学习率
        weight_decay=0.01,
        warmup_ratio=0.1,
        n_tabular_features=22,
        tabular_hidden_dim=128,     # 更大的隐藏层
        tabular_output_dim=64,
        fusion_hidden_dim=512,
        dropout=0.1
    )
    
    # 路径
    data_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/processed_data/processed_data.csv"
    output_dir = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/full_cv_output"
    
    # 创建训练器并开始训练
    trainer = FullPipelineTrainer(config, output_dir)
    results = trainer.train_cross_validation(data_path)
    
    log(f"\n🎉 Full pipeline training completed!")
    log(f"Results saved to {output_dir}")
    log(f"Best overall F1: {results['overall_best_f1']:.4f}")

if __name__ == "__main__":
    main()



