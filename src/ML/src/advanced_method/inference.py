"""
推理脚本 - 使用训练好的模型进行预测
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import argparse
from typing import List, Dict, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from model import TextTabularFusionModel, ModelConfig, create_tokenizer
from trainer import FakeReviewDataset

class ModelInference:
    """
    单模型推理器
    """
    def __init__(self, model_dir: str, device: Optional[str] = None):
        self.model_dir = Path(model_dir)
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载配置和模型
        self._load_models()
        
    def _load_models(self):
        """
        加载所有fold的模型
        """
        self.models = []
        self.thresholds = []
        self.tokenizer = None
        
        # 检查是否有CV结果
        cv_summary_path = self.model_dir / 'cv_summary.json'
        if not cv_summary_path.exists():
            raise FileNotFoundError(f"CV summary not found in {self.model_dir}")
        
        with open(cv_summary_path, 'r') as f:
            cv_summary = json.load(f)
        
        self.config_dict = cv_summary['config']
        self.config = ModelConfig(**self.config_dict)
        
        # 创建tokenizer
        self.tokenizer = create_tokenizer(self.config.model_name)
        
        # 加载每个fold的模型
        n_folds = len(cv_summary['cross_validation_results'])
        
        for fold in range(n_folds):
            fold_dir = self.model_dir / f'fold_{fold}'
            model_path = fold_dir / 'best_model.pth'
            
            if not model_path.exists():
                print(f"Warning: Model for fold {fold} not found, skipping...")
                continue
            
            # 加载模型检查点
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 创建模型
            model = TextTabularFusionModel(
                model_name=self.config.model_name,
                n_tabular_features=self.config.n_tabular_features,
                tabular_hidden_dim=self.config.tabular_hidden_dim,
                tabular_output_dim=self.config.tabular_output_dim,
                fusion_hidden_dim=self.config.fusion_hidden_dim,
                dropout=self.config.dropout
            )
            
            # 加载权重
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            self.models.append(model)
            self.thresholds.append(checkpoint['threshold'])
        
        print(f"✅ Loaded {len(self.models)} models from {n_folds} folds")
        self.avg_threshold = np.mean(self.thresholds)
        print(f"   Average threshold: {self.avg_threshold:.3f}")
    
    def predict_batch(self, texts: List[str], tabular_features: np.ndarray, 
                     batch_size: int = 32, use_tta: bool = False) -> np.ndarray:
        """
        批量预测
        
        Args:
            texts: 文本列表
            tabular_features: 结构化特征 [n_samples, n_features]
            batch_size: 批处理大小
            use_tta: 是否使用测试时增强
        
        Returns:
            概率数组 [n_samples]
        """
        # 创建数据集
        df = pd.DataFrame({
            'text': texts,
            'label': [0] * len(texts)  # 占位符
        })
        
        # 添加特征列
        feature_columns = [f'f{i}' for i in range(1, tabular_features.shape[1] + 1)]
        for i, col in enumerate(feature_columns):
            df[col] = tabular_features[:, i]
        
        dataset = FakeReviewDataset(df, self.tokenizer, self.config.max_length, feature_columns)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                features = batch['features'].to(self.device)
                
                # 所有模型的预测
                batch_probs = []
                
                for model in self.models:
                    if use_tta:
                        # TTA: 原文本 + dropout变化
                        probs_list = []
                        
                        # 原始预测
                        model.eval()
                        logits = model(input_ids, attention_mask, features)
                        probs_list.append(torch.sigmoid(logits))
                        
                        # MC Dropout (如果模型支持)
                        model.train()  # 启用dropout
                        for _ in range(3):  # 3次MC dropout
                            logits = model(input_ids, attention_mask, features)
                            probs_list.append(torch.sigmoid(logits))
                        model.eval()
                        
                        # 平均TTA结果
                        batch_prob = torch.stack(probs_list).mean(dim=0)
                    else:
                        logits = model(input_ids, attention_mask, features)
                        batch_prob = torch.sigmoid(logits)
                    
                    batch_probs.append(batch_prob)
                
                # 平均所有模型的预测
                avg_probs = torch.stack(batch_probs).mean(dim=0)
                all_probs.extend(avg_probs.cpu().numpy())
        
        return np.array(all_probs)
    
    def predict_with_threshold(self, texts: List[str], tabular_features: np.ndarray,
                             threshold: Optional[float] = None, **kwargs) -> Dict:
        """
        预测并应用阈值
        """
        # 获取概率
        probs = self.predict_batch(texts, tabular_features, **kwargs)
        
        # 应用阈值
        if threshold is None:
            threshold = self.avg_threshold
        
        predictions = (probs > threshold).astype(int)
        
        return {
            'probabilities': probs,
            'predictions': predictions,
            'threshold': threshold
        }

class EnsembleInference:
    """
    集成模型推理器
    """
    def __init__(self, ensemble_config_path: str):
        self.ensemble_config_path = Path(ensemble_config_path)
        
        # 加载集成配置
        with open(self.ensemble_config_path, 'r') as f:
            self.ensemble_config = json.load(f)
        
        # 初始化单模型推理器
        self.model_inferences = {}
        
        for model_info in self.ensemble_config['models_info']:
            model_name = model_info['name']
            model_dir = model_info['model_dir']
            
            try:
                self.model_inferences[model_name] = ModelInference(model_dir)
                print(f"✅ Loaded model: {model_name}")
            except Exception as e:
                print(f"❌ Failed to load model {model_name}: {e}")
        
        self.weights = self.ensemble_config['weights']
        self.threshold = self.ensemble_config['threshold']
        self.model_names = self.ensemble_config['model_names']
        
        print(f"✅ Ensemble initialized with {len(self.model_inferences)} models")
        print(f"   Weights: {[f'{w:.3f}' for w in self.weights]}")
        print(f"   Threshold: {self.threshold:.3f}")
    
    def predict_batch(self, texts: List[str], tabular_features: np.ndarray, **kwargs) -> np.ndarray:
        """
        集成预测
        """
        # 获取每个模型的预测
        model_probs = []
        
        for model_name in self.model_names:
            if model_name in self.model_inferences:
                probs = self.model_inferences[model_name].predict_batch(texts, tabular_features, **kwargs)
                model_probs.append(probs)
            else:
                print(f"Warning: Model {model_name} not available for inference")
        
        if len(model_probs) != len(self.weights):
            raise ValueError(f"Number of available models ({len(model_probs)}) doesn't match weights ({len(self.weights)})")
        
        # 加权平均
        ensemble_probs = np.zeros_like(model_probs[0])
        for prob, weight in zip(model_probs, self.weights):
            ensemble_probs += weight * prob
        
        return ensemble_probs
    
    def predict_with_threshold(self, texts: List[str], tabular_features: np.ndarray, **kwargs) -> Dict:
        """
        集成预测并应用阈值
        """
        probs = self.predict_batch(texts, tabular_features, **kwargs)
        predictions = (probs > self.threshold).astype(int)
        
        return {
            'probabilities': probs,
            'predictions': predictions,
            'threshold': self.threshold
        }

def predict_from_csv(model_path: str, input_csv: str, output_csv: str, 
                    is_ensemble: bool = False, use_tta: bool = False):
    """
    从CSV文件预测
    """
    print(f"Loading data from {input_csv}")
    df = pd.read_csv(input_csv)
    
    # 提取文本和特征
    texts = df['text'].tolist()
    
    # 获取特征列
    feature_columns = [col for col in df.columns if col.startswith('f') and col[1:].isdigit()]
    if not feature_columns:
        # 如果没有f1, f2格式的列，尝试原始格式
        feature_columns = [col for col in df.columns if col.startswith('if_')]
        if feature_columns:
            print(f"Found original format features: {len(feature_columns)} columns")
            # 重命名为f1, f2格式
            feature_mapping = {col: f'f{i}' for i, col in enumerate(feature_columns, 1)}
            df = df.rename(columns=feature_mapping)
            feature_columns = list(feature_mapping.values())
    
    tabular_features = df[feature_columns].values
    
    print(f"Predicting {len(texts)} samples with {len(feature_columns)} features...")
    
    # 创建推理器
    if is_ensemble:
        predictor = EnsembleInference(model_path)
    else:
        predictor = ModelInference(model_path)
    
    # 预测
    results = predictor.predict_with_threshold(texts, tabular_features, use_tta=use_tta)
    
    # 保存结果
    output_df = df.copy()
    output_df['predicted_prob'] = results['probabilities']
    output_df['predicted_label'] = results['predictions']
    output_df['threshold_used'] = results['threshold']
    
    output_df.to_csv(output_csv, index=False)
    
    print(f"✅ Predictions saved to {output_csv}")
    print(f"   Positive predictions: {results['predictions'].sum()}/{len(results['predictions'])}")
    print(f"   Average probability: {results['probabilities'].mean():.3f}")

def main():
    """
    命令行接口
    """
    parser = argparse.ArgumentParser(description="Model Inference")
    parser.add_argument("--model_path", type=str, required=True, 
                       help="Path to model directory or ensemble config")
    parser.add_argument("--input_csv", type=str, required=True,
                       help="Input CSV file")
    parser.add_argument("--output_csv", type=str, required=True,
                       help="Output CSV file")
    parser.add_argument("--ensemble", action="store_true",
                       help="Use ensemble inference")
    parser.add_argument("--tta", action="store_true",
                       help="Use test time augmentation")
    
    args = parser.parse_args()
    
    predict_from_csv(
        args.model_path,
        args.input_csv, 
        args.output_csv,
        args.ensemble,
        args.tta
    )

if __name__ == "__main__":
    import sys
    # 如果直接运行，使用默认参数
    if len(sys.argv) == 1:
        # 示例用法
        model_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/model_output"
        input_csv = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/processed_data/processed_data.csv"
        output_csv = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/predictions.csv"
        
        try:
            predict_from_csv(model_path, input_csv, output_csv, use_tta=False)
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please train models first or check file paths")
    else:
        main()
