"""
训练脚本 - 实现K折交叉验证训练
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
# 使用PyTorch内置的学习率调度器
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
import os
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from model import TextTabularFusionModel, ModelConfig, create_model, create_tokenizer

class FakeReviewDataset(Dataset):
    """
    虚假评论检测数据集
    """
    def __init__(self, df, tokenizer, max_length=256, feature_columns=None):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        if feature_columns is None:
            self.feature_columns = [f'f{i}' for i in range(1, 23)]  # f1 to f22
        else:
            self.feature_columns = feature_columns
        
        print(f"Dataset initialized with {len(self.df)} samples")
        print(f"Feature columns: {self.feature_columns}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 文本处理
        text = str(row['text'])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 结构化特征
        features = torch.tensor(
            [row[col] for col in self.feature_columns], 
            dtype=torch.float32
        )
        
        # 标签
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'features': features,
            'label': label
        }

class Trainer:
    """
    训练器类
    """
    def __init__(self, config: ModelConfig, output_dir: str):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # 创建tokenizer
        self.tokenizer = create_tokenizer(config.model_name)
        
        # 存储训练历史
        self.training_history = {}
        
    def create_data_loaders(self, train_df, val_df):
        """
        创建数据加载器
        """
        train_dataset = FakeReviewDataset(
            train_df, self.tokenizer, self.config.max_length
        )
        val_dataset = FakeReviewDataset(
            val_df, self.tokenizer, self.config.max_length
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        return train_loader, val_loader
    
    def create_optimizer_and_scheduler(self, model, train_loader):
        """
        创建优化器和学习率调度器
        """
        # 分组参数：backbone使用较小学习率，fusion部分使用较大学习率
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
        
        # 使用PyTorch的学习率调度器
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=warmup_steps
        )
        
        return optimizer, scheduler
    
    def train_epoch(self, model, train_loader, optimizer, scheduler, criterion):
        """
        训练一个epoch
        """
        model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # 移动到设备
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            features = batch['features'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # 前向传播
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, features)
            loss = criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            # 记录
            total_loss += loss.item()
            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss, np.array(all_preds), np.array(all_labels)
    
    def validate(self, model, val_loader, criterion):
        """
        验证
        """
        model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                features = batch['features'].to(self.device)
                labels = batch['label'].to(self.device)
                
                logits = model(input_ids, attention_mask, features)
                loss = criterion(logits, labels)
                
                total_loss += loss.item()
                preds = torch.sigmoid(logits).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        return avg_loss, np.array(all_preds), np.array(all_labels)
    
    def find_best_threshold(self, y_true, y_probs):
        """
        寻找最佳阈值
        """
        thresholds = np.arange(0.1, 0.901, 0.001)
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in thresholds:
            y_pred = (y_probs > threshold).astype(int)
            f1 = f1_score(y_true, y_pred)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold, best_f1
    
    def evaluate_with_threshold(self, y_true, y_probs, threshold):
        """
        使用指定阈值评估
        """
        y_pred = (y_probs > threshold).astype(int)
        
        f1 = f1_score(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'f1': f1,
            'accuracy': acc,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
    
    def train_fold(self, fold, train_df, val_df):
        """
        训练单个fold
        """
        print(f"\n{'='*50}")
        print(f"Training Fold {fold}")
        print(f"{'='*50}")
        
        # 创建模型
        model = create_model(self.config).to(self.device)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # 创建数据加载器
        train_loader, val_loader = self.create_data_loaders(train_df, val_df)
        
        # 创建优化器和调度器
        optimizer, scheduler = self.create_optimizer_and_scheduler(model, train_loader)
        criterion = nn.BCEWithLogitsLoss()
        
        # 训练历史
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_f1': [],
            'val_acc': []
        }
        
        best_f1 = 0
        best_model_state = None
        
        # 训练循环
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            
            # 训练
            train_loss, train_preds, train_labels = self.train_epoch(
                model, train_loader, optimizer, scheduler, criterion
            )
            
            # 验证
            val_loss, val_preds, val_labels = self.validate(
                model, val_loader, criterion
            )
            
            # 寻找最佳阈值
            best_threshold, val_f1 = self.find_best_threshold(val_labels, val_preds)
            val_metrics = self.evaluate_with_threshold(val_labels, val_preds, best_threshold)
            
            # 记录历史
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_f1'].append(val_metrics['f1'])
            history['val_acc'].append(val_metrics['accuracy'])
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f} (threshold: {best_threshold:.3f})")
            print(f"Val Acc: {val_metrics['accuracy']:.4f}")
            
            # 保存最佳模型
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                best_model_state = model.state_dict().copy()
                best_threshold_final = best_threshold
                best_metrics = val_metrics.copy()
        
        # 保存模型和结果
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
        
        # 保存OOF预测
        model.load_state_dict(best_model_state)
        model.eval()
        with torch.no_grad():
            _, oof_probs, oof_labels = self.validate(model, val_loader, criterion)
        
        np.save(fold_dir / 'oof_probs.npy', oof_probs)
        np.save(fold_dir / 'oof_labels.npy', oof_labels)
        
        # 保存详细结果
        results = {
            'fold': fold,
            'best_f1': best_f1,
            'best_threshold': best_threshold_final,
            'best_metrics': best_metrics,
            'history': history
        }
        
        with open(fold_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Fold {fold} completed!")
        print(f"   Best F1: {best_f1:.4f}")
        print(f"   Best Threshold: {best_threshold_final:.3f}")
        
        return results
    
    def train_cross_validation(self, data_path):
        """
        执行K折交叉验证训练
        """
        print(f"Starting {5}-Fold Cross Validation Training")
        print(f"Output directory: {self.output_dir}")
        
        # 加载数据
        df = pd.read_csv(data_path)
        print(f"Loaded data: {df.shape}")
        
        all_results = []
        all_oof_probs = []
        all_oof_labels = []
        
        # 训练每个fold
        for fold in range(5):
            train_df = df[df['fold'] != fold].reset_index(drop=True)
            val_df = df[df['fold'] == fold].reset_index(drop=True)
            
            print(f"\nFold {fold}: Train={len(train_df)}, Val={len(val_df)}")
            
            # 训练fold
            fold_results = self.train_fold(fold, train_df, val_df)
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
        
        # 保存完整的OOF结果
        np.save(self.output_dir / 'oof_probs_all.npy', all_oof_probs)
        np.save(self.output_dir / 'oof_labels_all.npy', all_oof_labels)
        
        # 计算总体最佳阈值
        best_threshold_overall, best_f1_overall = self.find_best_threshold(
            all_oof_labels, all_oof_probs
        )
        overall_metrics = self.evaluate_with_threshold(
            all_oof_labels, all_oof_probs, best_threshold_overall
        )
        
        # 计算平均指标
        avg_f1 = np.mean([r['best_f1'] for r in all_results])
        avg_threshold = np.mean([r['best_threshold'] for r in all_results])
        
        # 保存总体结果
        summary = {
            'cross_validation_results': all_results,
            'average_f1': avg_f1,
            'average_threshold': avg_threshold,
            'overall_best_threshold': best_threshold_overall,
            'overall_best_f1': best_f1_overall,
            'overall_metrics': overall_metrics,
            'config': self.config.to_dict(),
            'timestamp': datetime.now().isoformat()
        }
        
        with open(self.output_dir / 'cv_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        # 打印总结
        print(f"\n{'='*60}")
        print(f"Cross Validation Summary")
        print(f"{'='*60}")
        print(f"Average F1: {avg_f1:.4f} ± {np.std([r['best_f1'] for r in all_results]):.4f}")
        print(f"Average Threshold: {avg_threshold:.3f}")
        print(f"Overall Best F1: {best_f1_overall:.4f} (threshold: {best_threshold_overall:.3f})")
        print(f"Overall Accuracy: {overall_metrics['accuracy']:.4f}")
        
        return summary

def main():
    """
    主函数
    """
    # 配置
    config = ModelConfig(
        model_name="roberta-base",  # 可以改为 "roberta-large" 或 "microsoft/deberta-v3-base"
        max_length=256,
        batch_size=8,
        num_epochs=3,  # 先用较少的epoch测试
        learning_rate=1e-5,
        fusion_lr=1e-4
    )
    
    # 路径
    data_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/processed_data/processed_data.csv"
    output_dir = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/model_output"
    
    # 创建训练器并开始训练
    trainer = Trainer(config, output_dir)
    results = trainer.train_cross_validation(data_path)
    
    print(f"\n✅ Training completed! Results saved to {output_dir}")

if __name__ == "__main__":
    main()
