"""
模型集成和阈值优化脚本
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class ThresholdOptimizer:
    """
    阈值优化器
    """
    def __init__(self, step_size: float = 0.001):
        self.step_size = step_size
    
    def find_best_threshold(self, y_true: np.ndarray, y_probs: np.ndarray) -> Tuple[float, float]:
        """
        寻找最佳F1阈值
        """
        thresholds = np.arange(0.1, 0.901, self.step_size)
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in thresholds:
            y_pred = (y_probs > threshold).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold, best_f1
    
    def evaluate_with_threshold(self, y_true: np.ndarray, y_probs: np.ndarray, 
                              threshold: float) -> Dict:
        """
        使用指定阈值评估
        """
        y_pred = (y_probs > threshold).astype(int)
        
        return {
            'threshold': threshold,
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'accuracy': accuracy_score(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        }

class EnsembleOptimizer:
    """
    集成优化器
    """
    def __init__(self, threshold_optimizer: ThresholdOptimizer):
        self.threshold_optimizer = threshold_optimizer
    
    def grid_search_weights(self, prob_arrays: List[np.ndarray], y_true: np.ndarray, 
                          weight_step: float = 0.05) -> Dict:
        """
        网格搜索最优权重
        """
        n_models = len(prob_arrays)
        
        if n_models == 2:
            return self._grid_search_2_models(prob_arrays, y_true, weight_step)
        elif n_models == 3:
            return self._grid_search_3_models(prob_arrays, y_true, weight_step)
        else:
            raise ValueError(f"Unsupported number of models: {n_models}")
    
    def _grid_search_2_models(self, prob_arrays: List[np.ndarray], y_true: np.ndarray, 
                             weight_step: float) -> Dict:
        """
        两个模型的权重网格搜索
        """
        pA, pB = prob_arrays
        best_result = {'f1': 0}
        
        weights = np.arange(0, 1.01, weight_step)
        
        for w in weights:
            # 加权平均
            p_blend = w * pA + (1 - w) * pB
            
            # 寻找最佳阈值
            best_threshold, best_f1 = self.threshold_optimizer.find_best_threshold(y_true, p_blend)
            
            if best_f1 > best_result['f1']:
                metrics = self.threshold_optimizer.evaluate_with_threshold(y_true, p_blend, best_threshold)
                best_result = {
                    'f1': best_f1,
                    'weights': [w, 1-w],
                    'threshold': best_threshold,
                    'blended_probs': p_blend,
                    'metrics': metrics
                }
        
        return best_result
    
    def _grid_search_3_models(self, prob_arrays: List[np.ndarray], y_true: np.ndarray, 
                             weight_step: float) -> Dict:
        """
        三个模型的权重网格搜索
        """
        pA, pB, pC = prob_arrays
        best_result = {'f1': 0}
        
        weights = np.arange(0, 1.01, weight_step)
        
        for wA in weights:
            for wB in weights:
                wC = 1 - wA - wB
                if wC < 0 or wC > 1:
                    continue
                
                # 加权平均
                p_blend = wA * pA + wB * pB + wC * pC
                
                # 寻找最佳阈值
                best_threshold, best_f1 = self.threshold_optimizer.find_best_threshold(y_true, p_blend)
                
                if best_f1 > best_result['f1']:
                    metrics = self.threshold_optimizer.evaluate_with_threshold(y_true, p_blend, best_threshold)
                    best_result = {
                        'f1': best_f1,
                        'weights': [wA, wB, wC],
                        'threshold': best_threshold,
                        'blended_probs': p_blend,
                        'metrics': metrics
                    }
        
        return best_result

class ModelEnsemble:
    """
    模型集成管理器
    """
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.threshold_optimizer = ThresholdOptimizer()
        self.ensemble_optimizer = EnsembleOptimizer(self.threshold_optimizer)
        
        self.models_info = []
        self.oof_results = {}
    
    def add_model(self, model_name: str, model_dir: str, description: str = ""):
        """
        添加模型到集成
        """
        model_path = Path(model_dir)
        
        # 检查必要文件
        if not (model_path / 'oof_probs_all.npy').exists():
            raise FileNotFoundError(f"OOF probabilities not found for {model_name}")
        
        if not (model_path / 'oof_labels_all.npy').exists():
            raise FileNotFoundError(f"OOF labels not found for {model_name}")
        
        # 加载OOF结果
        oof_probs = np.load(model_path / 'oof_probs_all.npy')
        oof_labels = np.load(model_path / 'oof_labels_all.npy')
        
        # 加载模型配置和结果
        cv_summary_path = model_path / 'cv_summary.json'
        if cv_summary_path.exists():
            with open(cv_summary_path, 'r') as f:
                cv_summary = json.load(f)
        else:
            cv_summary = {}
        
        # 计算单模型最佳阈值和指标
        best_threshold, best_f1 = self.threshold_optimizer.find_best_threshold(oof_labels, oof_probs)
        metrics = self.threshold_optimizer.evaluate_with_threshold(oof_labels, oof_probs, best_threshold)
        
        model_info = {
            'name': model_name,
            'description': description,
            'model_dir': str(model_path),
            'best_threshold': best_threshold,
            'best_f1': best_f1,
            'metrics': metrics,
            'cv_summary': cv_summary
        }
        
        self.models_info.append(model_info)
        self.oof_results[model_name] = {
            'probs': oof_probs,
            'labels': oof_labels
        }
        
        print(f"✅ Added model '{model_name}': F1={best_f1:.4f}, Threshold={best_threshold:.3f}")
        
        return model_info
    
    def optimize_ensemble(self, weight_step: float = 0.05) -> Dict:
        """
        优化集成权重
        """
        if len(self.models_info) < 2:
            raise ValueError("At least 2 models required for ensemble")
        
        print(f"\nOptimizing ensemble of {len(self.models_info)} models...")
        
        # 获取所有模型的OOF概率
        model_names = [info['name'] for info in self.models_info]
        prob_arrays = [self.oof_results[name]['probs'] for name in model_names]
        
        # 使用第一个模型的标签（所有模型的标签应该相同）
        y_true = self.oof_results[model_names[0]]['labels']
        
        # 优化集成权重
        best_ensemble = self.ensemble_optimizer.grid_search_weights(prob_arrays, y_true, weight_step)
        
        # 添加模型信息
        best_ensemble['model_names'] = model_names
        best_ensemble['individual_results'] = [
            {
                'name': info['name'],
                'f1': info['best_f1'],
                'threshold': info['best_threshold']
            }
            for info in self.models_info
        ]
        
        # 计算提升
        best_individual_f1 = max([info['best_f1'] for info in self.models_info])
        ensemble_improvement = best_ensemble['f1'] - best_individual_f1
        
        best_ensemble['ensemble_improvement'] = ensemble_improvement
        
        print(f"✅ Ensemble optimization completed!")
        print(f"   Best individual F1: {best_individual_f1:.4f}")
        print(f"   Ensemble F1: {best_ensemble['f1']:.4f}")
        print(f"   Improvement: +{ensemble_improvement:.4f}")
        print(f"   Optimal weights: {[f'{w:.3f}' for w in best_ensemble['weights']]}")
        print(f"   Optimal threshold: {best_ensemble['threshold']:.3f}")
        
        return best_ensemble
    
    def save_ensemble_results(self, ensemble_result: Dict, filename: str = None):
        """
        保存集成结果
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ensemble_results_{timestamp}.json"
        
        # 准备保存的数据（移除numpy数组）
        save_data = ensemble_result.copy()
        if 'blended_probs' in save_data:
            # 保存概率到单独的文件
            probs_filename = filename.replace('.json', '_probs.npy')
            np.save(self.output_dir / probs_filename, save_data['blended_probs'])
            save_data['blended_probs_file'] = probs_filename
            del save_data['blended_probs']
        
        # 添加时间戳和模型信息
        save_data['timestamp'] = datetime.now().isoformat()
        save_data['models_info'] = self.models_info
        
        # 保存JSON
        with open(self.output_dir / filename, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"📁 Ensemble results saved to {self.output_dir / filename}")
        
        return filename
    
    def create_ensemble_report(self, ensemble_result: Dict):
        """
        创建集成报告
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.output_dir / f"ensemble_report_{timestamp}.md"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# 模型集成优化报告\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 单模型结果
            f.write("## 单模型结果\n\n")
            f.write("| 模型名称 | F1 Score | 最佳阈值 | 准确率 |\n")
            f.write("|---------|----------|----------|--------|\n")
            
            for result in ensemble_result['individual_results']:
                model_info = next(info for info in self.models_info if info['name'] == result['name'])
                f.write(f"| {result['name']} | {result['f1']:.4f} | {result['threshold']:.3f} | {model_info['metrics']['accuracy']:.4f} |\n")
            
            # 集成结果
            f.write("\n## 集成结果\n\n")
            f.write(f"- **集成F1 Score**: {ensemble_result['f1']:.4f}\n")
            f.write(f"- **最佳阈值**: {ensemble_result['threshold']:.3f}\n")
            f.write(f"- **准确率**: {ensemble_result['metrics']['accuracy']:.4f}\n")
            f.write(f"- **相比最佳单模型提升**: +{ensemble_result['ensemble_improvement']:.4f}\n\n")
            
            # 权重分配
            f.write("### 最优权重分配\n\n")
            for i, (name, weight) in enumerate(zip(ensemble_result['model_names'], ensemble_result['weights'])):
                f.write(f"- {name}: {weight:.3f}\n")
            
            # 详细指标
            f.write("\n## 详细评估指标\n\n")
            metrics = ensemble_result['metrics']
            f.write(f"- **精确率 (Precision)**: {metrics['classification_report']['1']['precision']:.4f}\n")
            f.write(f"- **召回率 (Recall)**: {metrics['classification_report']['1']['recall']:.4f}\n")
            f.write(f"- **F1 Score**: {metrics['classification_report']['1']['f1-score']:.4f}\n")
            f.write(f"- **准确率 (Accuracy)**: {metrics['accuracy']:.4f}\n\n")
            
            # 混淆矩阵
            cm = metrics['confusion_matrix']
            f.write("### 混淆矩阵\n\n")
            f.write("```\n")
            f.write(f"真实\\预测    0    1\n")
            f.write(f"    0     {cm[0][0]:4d} {cm[0][1]:4d}\n")
            f.write(f"    1     {cm[1][0]:4d} {cm[1][1]:4d}\n")
            f.write("```\n\n")
        
        print(f"📄 Ensemble report saved to {report_path}")
        return report_path

def main():
    """
    示例用法
    """
    # 创建集成管理器
    ensemble = ModelEnsemble("/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/ensemble_output")
    
    # 添加模型（需要先训练好模型）
    try:
        model_dir = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/model_output"
        ensemble.add_model("RoBERTa-Base", model_dir, "RoBERTa-base with tabular features")
        
        # 如果有其他模型，可以继续添加
        # ensemble.add_model("DeBERTa-Base", "/path/to/deberta/model", "DeBERTa-base with tabular features")
        
        # 优化集成（单模型情况下会跳过）
        if len(ensemble.models_info) >= 2:
            ensemble_result = ensemble.optimize_ensemble(weight_step=0.05)
            
            # 保存结果
            ensemble.save_ensemble_results(ensemble_result)
            ensemble.create_ensemble_report(ensemble_result)
        else:
            print("Only one model available. Ensemble optimization requires at least 2 models.")
            
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please train models first using trainer.py")

if __name__ == "__main__":
    main()
