"""
训练监控脚本 - 检查训练进度
"""
import json
import os
from pathlib import Path
import time
from datetime import datetime

def monitor_training():
    """监控训练进度"""
    output_dir = Path("/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/full_cv_output")
    
    print("🔍 Training Progress Monitor")
    print("=" * 50)
    
    if not output_dir.exists():
        print("❌ Output directory not found. Training may not have started yet.")
        return
    
    # 检查各fold的训练状态
    for fold in range(5):
        fold_dir = output_dir / f'fold_{fold}'
        print(f"\nFold {fold}:")
        
        if not fold_dir.exists():
            print("  ⏳ Not started yet")
            continue
            
        # 检查是否有模型文件
        model_file = fold_dir / 'best_model.pth'
        results_file = fold_dir / 'results.json'
        
        if model_file.exists() and results_file.exists():
            # 读取结果
            try:
                with open(results_file, 'r') as f:
                    results = json.load(f)
                
                print(f"  ✅ Completed!")
                print(f"     F1 Score: {results['best_f1']:.4f}")
                print(f"     Accuracy: {results['best_metrics']['accuracy']:.4f}")
                print(f"     Threshold: {results['best_threshold']:.3f}")
                
            except Exception as e:
                print(f"  ⚠️  Results file corrupted: {e}")
        else:
            print("  🔄 In progress...")
    
    # 检查总体结果
    cv_summary_file = output_dir / 'cv_summary.json'
    if cv_summary_file.exists():
        print(f"\n🎉 TRAINING COMPLETED!")
        print("=" * 50)
        
        try:
            with open(cv_summary_file, 'r') as f:
                summary = json.load(f)
            
            print(f"Overall Results:")
            print(f"  Average F1: {summary['average_f1']:.4f} ± {summary['std_f1']:.4f}")
            print(f"  Average Accuracy: {summary['average_accuracy']:.4f} ± {summary['std_accuracy']:.4f}")
            print(f"  Overall F1: {summary['overall_best_f1']:.4f}")
            print(f"  Overall Accuracy: {summary['overall_metrics']['accuracy']:.4f}")
            
            print(f"\nIndividual Fold Results:")
            for fold_result in summary['individual_fold_results']:
                print(f"  Fold {fold_result['fold']}: F1={fold_result['f1']:.4f}, "
                      f"Acc={fold_result['accuracy']:.4f}")
                      
        except Exception as e:
            print(f"❌ Error reading summary: {e}")
    else:
        print(f"\n⏳ Training still in progress...")
    
    # 检查进程
    import subprocess
    try:
        result = subprocess.run(['ps', 'aux'], capture_output=True, text=True)
        if 'full_pipeline_train.py' in result.stdout:
            print(f"\n🔄 Training process is still running")
        else:
            print(f"\n⚠️  No training process found")
    except:
        pass

if __name__ == "__main__":
    monitor_training()



