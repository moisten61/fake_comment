"""
数据预处理脚本
将原始CSV数据转换为训练所需的格式
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import os
from pathlib import Path

def load_and_preprocess_data(csv_path):
    """
    加载并预处理数据
    """
    print(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # 检查数据质量
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Label distribution: {df['is_fake'].value_counts()}")
    
    # 重命名列以匹配算法文档的格式
    column_mapping = {
        'comment_text': 'text',
        'is_fake': 'label'
    }
    
    # 获取22个特征列（以if_开头的列）
    feature_columns = [col for col in df.columns if col.startswith('if_')]
    print(f"Found {len(feature_columns)} feature columns: {feature_columns}")
    
    # 重命名特征列为f1, f2, ..., f22
    for i, col in enumerate(feature_columns, 1):
        column_mapping[col] = f'f{i}'
    
    df_processed = df.rename(columns=column_mapping)
    
    # 选择需要的列
    required_cols = ['text', 'label'] + [f'f{i}' for i in range(1, len(feature_columns) + 1)]
    df_final = df_processed[required_cols].copy()
    
    # 清理文本数据
    df_final['text'] = df_final['text'].astype(str)
    df_final['text'] = df_final['text'].str.strip()
    
    # 确保特征列都是数值型
    feature_cols = [f'f{i}' for i in range(1, len(feature_columns) + 1)]
    for col in feature_cols:
        df_final[col] = pd.to_numeric(df_final[col], errors='coerce').fillna(0).astype(int)
    
    # 检查文本长度分布
    text_lengths = df_final['text'].str.len()
    print(f"Text length statistics:")
    print(f"  Mean: {text_lengths.mean():.1f}")
    print(f"  Median: {text_lengths.median():.1f}")
    print(f"  95th percentile: {text_lengths.quantile(0.95):.1f}")
    print(f"  Max: {text_lengths.max()}")
    
    return df_final, len(feature_columns)

def create_stratified_folds(df, n_splits=5, random_state=42):
    """
    创建分层K折划分
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    df['fold'] = -1
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['label'])):
        df.loc[val_idx, 'fold'] = fold
    
    print(f"Created {n_splits} folds:")
    for fold in range(n_splits):
        fold_data = df[df['fold'] == fold]
        print(f"  Fold {fold}: {len(fold_data)} samples, "
              f"positive ratio: {fold_data['label'].mean():.3f}")
    
    return df

def save_processed_data(df, output_dir):
    """
    保存处理后的数据
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 保存完整数据
    full_path = output_dir / 'processed_data.csv'
    df.to_csv(full_path, index=False)
    print(f"Saved processed data to {full_path}")
    
    # 分别保存每个fold的数据（可选）
    for fold in range(5):
        train_data = df[df['fold'] != fold]
        val_data = df[df['fold'] == fold]
        
        train_path = output_dir / f'train_fold_{fold}.csv'
        val_path = output_dir / f'val_fold_{fold}.csv'
        
        train_data.to_csv(train_path, index=False)
        val_data.to_csv(val_path, index=False)
    
    print(f"Saved fold-specific data to {output_dir}")

def main():
    # 设置路径
    csv_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/feature_analysis_results_400x2_gpt-5-chat.csv"
    output_dir = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/processed_data"
    
    # 处理数据
    df, n_features = load_and_preprocess_data(csv_path)
    df = create_stratified_folds(df)
    save_processed_data(df, output_dir)
    
    print(f"\n✅ Data preprocessing completed!")
    print(f"   - Total samples: {len(df)}")
    print(f"   - Features: {n_features}")
    print(f"   - Output directory: {output_dir}")

if __name__ == "__main__":
    main()
