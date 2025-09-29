"""
完整训练流程脚本
按照算法文档的步骤执行完整的训练和评估流程
"""
import os
import sys
from pathlib import Path
import argparse
from datetime import datetime

# 添加当前目录到Python路径
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

from data_preprocessing import main as preprocess_data
from trainer import main as train_models
from ensemble import main as ensemble_models
from model import ModelConfig

def run_full_pipeline(
    csv_path: str,
    output_base_dir: str,
    model_configs: list = None,
    skip_preprocessing: bool = False,
    skip_training: bool = False,
    skip_ensemble: bool = False
):
    """
    运行完整的训练流程
    
    Args:
        csv_path: 原始CSV数据路径
        output_base_dir: 输出目录基础路径
        model_configs: 模型配置列表
        skip_preprocessing: 跳过数据预处理
        skip_training: 跳过模型训练
        skip_ensemble: 跳过模型集成
    """
    print("🚀 Starting Full Training Pipeline")
    print("=" * 60)
    
    # 创建时间戳目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pipeline_dir = Path(output_base_dir) / f"pipeline_{timestamp}"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Pipeline output directory: {pipeline_dir}")
    
    # 步骤1: 数据预处理
    if not skip_preprocessing:
        print("\n📊 Step 1: Data Preprocessing")
        print("-" * 30)
        
        processed_data_dir = pipeline_dir / "processed_data"
        
        # 修改data_preprocessing.py中的路径
        import data_preprocessing
        data_preprocessing.csv_path = csv_path
        data_preprocessing.output_dir = str(processed_data_dir)
        
        try:
            preprocess_data()
            processed_csv = processed_data_dir / "processed_data.csv"
            print(f"✅ Data preprocessing completed: {processed_csv}")
        except Exception as e:
            print(f"❌ Data preprocessing failed: {e}")
            return None
    else:
        processed_csv = Path(csv_path)
        print(f"⏭️  Skipping data preprocessing, using: {processed_csv}")
    
    # 默认模型配置
    if model_configs is None:
        model_configs = [
            {
                'name': 'roberta_base',
                'model_name': 'roberta-base',
                'max_length': 256,
                'batch_size': 8,
                'num_epochs': 3,
                'learning_rate': 1e-5,
                'fusion_lr': 1e-4
            },
            # 可以添加更多模型配置
            # {
            #     'name': 'deberta_base',
            #     'model_name': 'microsoft/deberta-v3-base',
            #     'max_length': 256,
            #     'batch_size': 8,
            #     'num_epochs': 3,
            #     'learning_rate': 1e-5,
            #     'fusion_lr': 1e-4
            # }
        ]
    
    trained_models = []
    
    # 步骤2-6: 训练多个模型
    if not skip_training:
        for i, config_dict in enumerate(model_configs):
            print(f"\n🤖 Step {2+i}: Training Model {config_dict['name']}")
            print("-" * 40)
            
            model_output_dir = pipeline_dir / f"model_{config_dict['name']}"
            
            # 创建模型配置
            config = ModelConfig(**{k: v for k, v in config_dict.items() if k != 'name'})
            
            # 修改trainer.py中的路径
            import trainer
            trainer.data_path = str(processed_csv)
            trainer.output_dir = str(model_output_dir)
            trainer.config = config
            
            try:
                # 创建训练器并训练
                from trainer import Trainer
                trainer_instance = Trainer(config, str(model_output_dir))
                results = trainer_instance.train_cross_validation(str(processed_csv))
                
                trained_models.append({
                    'name': config_dict['name'],
                    'output_dir': str(model_output_dir),
                    'config': config_dict,
                    'results': results
                })
                
                print(f"✅ Model {config_dict['name']} training completed")
                print(f"   Average F1: {results['average_f1']:.4f}")
                
            except Exception as e:
                print(f"❌ Model {config_dict['name']} training failed: {e}")
                continue
    else:
        print("⏭️  Skipping model training")
    
    # 步骤8: 模型集成
    if not skip_ensemble and len(trained_models) >= 2:
        print(f"\n🔗 Step 8: Model Ensemble")
        print("-" * 30)
        
        ensemble_output_dir = pipeline_dir / "ensemble"
        
        try:
            from ensemble import ModelEnsemble
            
            ensemble = ModelEnsemble(str(ensemble_output_dir))
            
            # 添加所有训练好的模型
            for model_info in trained_models:
                ensemble.add_model(
                    model_info['name'],
                    model_info['output_dir'],
                    f"Model trained with {model_info['config']['model_name']}"
                )
            
            # 优化集成
            ensemble_result = ensemble.optimize_ensemble(weight_step=0.05)
            
            # 保存结果
            ensemble.save_ensemble_results(ensemble_result)
            ensemble.create_ensemble_report(ensemble_result)
            
            print(f"✅ Ensemble optimization completed")
            print(f"   Ensemble F1: {ensemble_result['f1']:.4f}")
            print(f"   Improvement: +{ensemble_result['ensemble_improvement']:.4f}")
            
        except Exception as e:
            print(f"❌ Ensemble optimization failed: {e}")
    
    elif len(trained_models) < 2:
        print("⏭️  Skipping ensemble (need at least 2 trained models)")
    else:
        print("⏭️  Skipping ensemble optimization")
    
    # 生成完整报告
    print(f"\n📋 Generating Pipeline Report")
    print("-" * 30)
    
    report_path = pipeline_dir / "pipeline_report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 完整训练流程报告\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"流程目录: {pipeline_dir}\n\n")
        
        f.write("## 数据信息\n")
        f.write(f"- 原始数据: {csv_path}\n")
        f.write(f"- 处理后数据: {processed_csv}\n\n")
        
        f.write("## 训练的模型\n")
        for model_info in trained_models:
            f.write(f"### {model_info['name']}\n")
            f.write(f"- 模型: {model_info['config']['model_name']}\n")
            f.write(f"- F1 Score: {model_info['results']['average_f1']:.4f}\n")
            f.write(f"- 输出目录: {model_info['output_dir']}\n\n")
        
        f.write("## 使用方法\n")
        f.write("### 单模型推理\n")
        f.write("```python\n")
        f.write("from inference import ModelInference\n")
        f.write(f"predictor = ModelInference('{trained_models[0]['output_dir'] if trained_models else 'model_dir'}')\n")
        f.write("results = predictor.predict_with_threshold(texts, features)\n")
        f.write("```\n\n")
        
        if len(trained_models) >= 2:
            f.write("### 集成模型推理\n")
            f.write("```python\n")
            f.write("from inference import EnsembleInference\n")
            f.write(f"predictor = EnsembleInference('{ensemble_output_dir}/ensemble_results_*.json')\n")
            f.write("results = predictor.predict_with_threshold(texts, features)\n")
            f.write("```\n\n")
    
    print(f"📄 Pipeline report saved to {report_path}")
    
    print(f"\n🎉 Full Pipeline Completed!")
    print(f"   Output directory: {pipeline_dir}")
    print(f"   Trained models: {len(trained_models)}")
    
    return {
        'pipeline_dir': str(pipeline_dir),
        'trained_models': trained_models,
        'processed_csv': str(processed_csv)
    }

def main():
    """
    命令行接口
    """
    parser = argparse.ArgumentParser(description="Run Full Training Pipeline")
    parser.add_argument("--csv_path", type=str, required=True,
                       help="Path to input CSV file")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Base output directory")
    parser.add_argument("--skip_preprocessing", action="store_true",
                       help="Skip data preprocessing")
    parser.add_argument("--skip_training", action="store_true", 
                       help="Skip model training")
    parser.add_argument("--skip_ensemble", action="store_true",
                       help="Skip ensemble optimization")
    parser.add_argument("--model_name", type=str, default="roberta-base",
                       help="Model name to use")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size")
    
    args = parser.parse_args()
    
    # 创建模型配置
    model_configs = [{
        'name': args.model_name.replace('/', '_'),
        'model_name': args.model_name,
        'max_length': 256,
        'batch_size': args.batch_size,
        'num_epochs': args.epochs,
        'learning_rate': 1e-5,
        'fusion_lr': 1e-4
    }]
    
    run_full_pipeline(
        csv_path=args.csv_path,
        output_base_dir=args.output_dir,
        model_configs=model_configs,
        skip_preprocessing=args.skip_preprocessing,
        skip_training=args.skip_training,
        skip_ensemble=args.skip_ensemble
    )

if __name__ == "__main__":
    # 如果直接运行，使用默认参数
    if len(sys.argv) == 1:
        # 默认配置
        csv_path = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/feature_analysis_results_400x2_gpt-5-chat.csv"
        output_dir = "/Users/a1/Desktop/重要文件/研究/ai虚假检测/algorithm/src/ML/src/advanced_method/training_output"
        
        run_full_pipeline(
            csv_path=csv_path,
            output_base_dir=output_dir
        )
    else:
        main()
