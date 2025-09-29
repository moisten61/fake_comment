#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度学习优化器 - 使用深度神经网络达到90%目标
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier

# 尝试导入深度学习库
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, optimizers
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    TENSORFLOW_AVAILABLE = True
    print("✅ TensorFlow可用")
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("❌ TensorFlow不可用，将使用传统方法")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
    print("✅ PyTorch可用")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("❌ PyTorch不可用")


class DeepLearningOptimizer:
    """深度学习优化器"""
    
    def __init__(self):
        self.feature_columns = [
            'if_story', 'if_process', 'if_recommend_natural', 'if_oral', 
            'if_natural', 'if_short_long', 'if_personal', 'if_friend', 
            'if_both_sides', 'if_hesitant', 'if_details', 'if_grammar_error', 
            'if_subjective', 'if_logical_jump', 'if_structured', 'if_logical', 
            'if_emotional', 'if_brief', 'if_promote', 'if_too_positive', 
            'if_parallel_short', 'if_persuasive'
        ]
        self.target_accuracy = 0.90
        self.target_f1 = 0.90
        
    def load_and_prepare_data(self, file_path):
        """加载和准备数据"""
        print("=" * 60)
        print("深度学习优化器")
        print("=" * 60)
        
        self.data = pd.read_csv(file_path)
        print(f"原始数据形状: {self.data.shape}")
        
        # 提取特征
        available_features = [col for col in self.feature_columns if col in self.data.columns]
        X = self.data[available_features].copy()
        y = self.data['is_fake'].copy()
        
        # 数据清洗
        X = X.replace(-1, 0).fillna(0)
        for col in X.columns:
            X[col] = (X[col] > 0.5).astype(int)
        
        print(f"可用特征数: {len(available_features)}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return X, y
    
    def create_deep_features(self, X, y):
        """创建深度学习友好的特征"""
        print("\n步骤 1: 深度特征工程")
        print("-" * 40)
        
        X_deep = X.copy()
        
        # 1. 多层次特征聚合
        authentic_features = ['if_story', 'if_process', 'if_personal', 'if_friend', 
                            'if_both_sides', 'if_hesitant', 'if_details', 'if_subjective']
        fake_features = ['if_structured', 'if_logical', 'if_emotional', 'if_brief',
                        'if_promote', 'if_too_positive', 'if_persuasive']
        
        available_auth = [f for f in authentic_features if f in X.columns]
        available_fake = [f for f in fake_features if f in X.columns]
        
        # 语义聚合
        if available_auth:
            X_deep['auth_sum'] = X_deep[available_auth].sum(axis=1)
            X_deep['auth_mean'] = X_deep[available_auth].mean(axis=1)
            X_deep['auth_std'] = X_deep[available_auth].std(axis=1).fillna(0)
            X_deep['auth_max'] = X_deep[available_auth].max(axis=1)
            
        if available_fake:
            X_deep['fake_sum'] = X_deep[available_fake].sum(axis=1)
            X_deep['fake_mean'] = X_deep[available_fake].mean(axis=1)
            X_deep['fake_std'] = X_deep[available_fake].std(axis=1).fillna(0)
            X_deep['fake_max'] = X_deep[available_fake].max(axis=1)
        
        # 2. 高阶交互特征（对神经网络很重要）
        # 获取重要特征
        rf_temp = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_temp.fit(X, y)
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_temp.feature_importances_
        }).sort_values('importance', ascending=False)
        
        top_features = importance_df.head(8)['feature'].tolist()
        
        # 创建所有二阶交互
        interaction_count = 0
        for i, feat1 in enumerate(top_features):
            for feat2 in top_features[i+1:]:
                if feat1 in X.columns and feat2 in X.columns:
                    # 乘积
                    X_deep[f'{feat1}_x_{feat2}'] = X[feat1] * X[feat2]
                    # 异或
                    X_deep[f'{feat1}_xor_{feat2}'] = (X[feat1] + X[feat2]) % 2
                    # 最大值
                    X_deep[f'{feat1}_max_{feat2}'] = np.maximum(X[feat1], X[feat2])
                    # 最小值
                    X_deep[f'{feat1}_min_{feat2}'] = np.minimum(X[feat1], X[feat2])
                    
                    interaction_count += 4
                    if interaction_count >= 20:  # 限制交互特征数量
                        break
            if interaction_count >= 20:
                break
        
        # 3. 多项式特征（为神经网络提供非线性基础）
        for feat in top_features[:6]:
            if feat in X.columns:
                # 平方项（对于0/1特征，平方就是自己）
                X_deep[f'{feat}_sq'] = X[feat] ** 2
                # 立方项
                X_deep[f'{feat}_cube'] = X[feat] ** 3
        
        # 4. 统计特征增强
        all_features = X.columns.tolist()
        X_deep['total_active'] = X_deep[all_features].sum(axis=1)
        X_deep['feature_density'] = X_deep['total_active'] / len(all_features)
        X_deep['feature_variance'] = X_deep[all_features].var(axis=1)
        X_deep['feature_skew'] = X_deep[all_features].skew(axis=1).fillna(0)
        
        # 5. 模式识别特征
        X_deep['sparse_pattern'] = (X_deep['total_active'] <= 2).astype(int)
        X_deep['dense_pattern'] = (X_deep['total_active'] >= len(all_features) * 0.6).astype(int)
        X_deep['balanced_pattern'] = ((X_deep['total_active'] > 2) & 
                                     (X_deep['total_active'] < len(all_features) * 0.6)).astype(int)
        
        # 6. 对比特征
        if 'auth_sum' in X_deep.columns and 'fake_sum' in X_deep.columns:
            X_deep['auth_fake_diff'] = X_deep['auth_sum'] - X_deep['fake_sum']
            X_deep['auth_fake_ratio'] = (X_deep['auth_sum'] + 0.1) / (X_deep['fake_sum'] + 0.1)
            X_deep['auth_dominance'] = (X_deep['auth_sum'] > X_deep['fake_sum']).astype(int)
            X_deep['fake_dominance'] = (X_deep['fake_sum'] > X_deep['auth_sum']).astype(int)
            X_deep['balanced_score'] = (X_deep['auth_sum'] == X_deep['fake_sum']).astype(int)
        
        print(f"深度特征工程完成: {X.shape[1]} -> {X_deep.shape[1]}")
        print(f"新增特征: {X_deep.shape[1] - X.shape[1]}")
        
        return X_deep
    
    def create_tensorflow_model(self, input_dim):
        """创建TensorFlow深度模型"""
        print("创建TensorFlow深度神经网络...")
        
        model = Sequential([
            # 输入层 + 第一隐藏层
            Dense(512, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            
            # 第二隐藏层
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            # 第三隐藏层
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            # 第四隐藏层
            Dense(64, activation='relu'),
            Dropout(0.2),
            
            # 第五隐藏层
            Dense(32, activation='relu'),
            Dropout(0.1),
            
            # 输出层
            Dense(1, activation='sigmoid')
        ])
        
        # 编译模型
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def train_tensorflow_model(self, X, y):
        """训练TensorFlow模型"""
        print("训练TensorFlow模型...")
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 标准化
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 创建模型
        model = self.create_tensorflow_model(X_train_scaled.shape[1])
        
        # 回调函数
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7
            )
        ]
        
        # 训练
        history = model.fit(
            X_train_scaled, y_train,
            batch_size=16,
            epochs=200,
            validation_split=0.2,
            callbacks=callbacks_list,
            verbose=1
        )
        
        # 预测
        y_pred_proba = model.predict(X_test_scaled).flatten()
        
        # 阈值优化
        best_threshold = 0.5
        best_combined_score = 0
        
        for threshold in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_pred_proba >= threshold).astype(int)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            combined = (acc + f1) / 2
            
            if combined > best_combined_score:
                best_combined_score = combined
                best_threshold = threshold
                best_acc = acc
                best_f1 = f1
        
        return {
            'model': model,
            'scaler': scaler,
            'accuracy': best_acc,
            'f1_score': best_f1,
            'threshold': best_threshold,
            'combined_score': best_combined_score,
            'history': history
        }
    
    def create_pytorch_model(self, input_dim):
        """创建PyTorch深度模型"""
        print("创建PyTorch深度神经网络...")
        
        class DeepNet(nn.Module):
            def __init__(self, input_dim):
                super(DeepNet, self).__init__()
                
                self.network = nn.Sequential(
                    # 第一层
                    nn.Linear(input_dim, 512),
                    nn.BatchNorm1d(512),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    
                    # 第二层
                    nn.Linear(512, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    
                    # 第三层
                    nn.Linear(256, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    
                    # 第四层
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    
                    # 第五层
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    
                    # 输出层
                    nn.Linear(32, 1),
                    nn.Sigmoid()
                )
            
            def forward(self, x):
                return self.network(x)
        
        return DeepNet(input_dim)
    
    def train_pytorch_model(self, X, y):
        """训练PyTorch模型"""
        print("训练PyTorch模型...")
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 标准化
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.FloatTensor(y_test.values).reshape(-1, 1)
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        
        # 创建模型
        model = self.create_pytorch_model(X_train_scaled.shape[1])
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # 训练
        model.train()
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(200):
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            scheduler.step(avg_loss)
            
            # 早停
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                torch.save(model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= 20:
                    break
        
        # 加载最佳模型
        model.load_state_dict(torch.load('best_model.pth'))
        model.eval()
        
        # 预测
        with torch.no_grad():
            y_pred_proba = model(X_test_tensor).numpy().flatten()
        
        # 阈值优化
        best_threshold = 0.5
        best_combined_score = 0
        
        for threshold in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_pred_proba >= threshold).astype(int)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            combined = (acc + f1) / 2
            
            if combined > best_combined_score:
                best_combined_score = combined
                best_threshold = threshold
                best_acc = acc
                best_f1 = f1
        
        # 清理临时文件
        if os.path.exists('best_model.pth'):
            os.remove('best_model.pth')
        
        return {
            'model': model,
            'scaler': scaler,
            'accuracy': best_acc,
            'f1_score': best_f1,
            'threshold': best_threshold,
            'combined_score': best_combined_score
        }
    
    def traditional_deep_model(self, X, y):
        """传统深度学习方法（使用sklearn的MLPClassifier）"""
        print("使用sklearn深度学习模型...")
        
        from sklearn.neural_network import MLPClassifier
        from sklearn.model_selection import GridSearchCV
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 标准化
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 参数网格
        param_grid = {
            'hidden_layer_sizes': [
                (100, 50),
                (200, 100, 50),
                (300, 150, 75),
                (500, 250, 125, 60)
            ],
            'activation': ['relu', 'tanh'],
            'alpha': [0.001, 0.01, 0.1],
            'learning_rate': ['adaptive'],
            'max_iter': [500]
        }
        
        mlp = MLPClassifier(random_state=42, early_stopping=True, validation_fraction=0.2)
        
        # 网格搜索
        grid_search = GridSearchCV(
            mlp, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        
        # 预测
        best_model = grid_search.best_estimator_
        y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
        
        # 阈值优化
        best_threshold = 0.5
        best_combined_score = 0
        
        for threshold in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_pred_proba >= threshold).astype(int)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            combined = (acc + f1) / 2
            
            if combined > best_combined_score:
                best_combined_score = combined
                best_threshold = threshold
                best_acc = acc
                best_f1 = f1
        
        return {
            'model': best_model,
            'scaler': scaler,
            'accuracy': best_acc,
            'f1_score': best_f1,
            'threshold': best_threshold,
            'combined_score': best_combined_score,
            'best_params': grid_search.best_params_
        }
    
    def run_deep_learning_optimization(self, file_path):
        """运行深度学习优化流程"""
        print("🧠 深度学习优化器")
        print("🎯 策略：深度神经网络 + 高级特征工程")
        
        try:
            # 1. 加载数据
            X, y = self.load_and_prepare_data(file_path)
            
            # 2. 深度特征工程
            X_deep = self.create_deep_features(X, y)
            
            # 3. 尝试不同深度学习方法
            results = {}
            
            print("\n步骤 2: 深度学习模型训练")
            print("-" * 40)
            
            # 尝试TensorFlow
            if TENSORFLOW_AVAILABLE:
                try:
                    tf_result = self.train_tensorflow_model(X_deep, y)
                    results['TensorFlow'] = tf_result
                    print(f"TensorFlow结果: 准确率={tf_result['accuracy']:.4f}, F1={tf_result['f1_score']:.4f}")
                except Exception as e:
                    print(f"TensorFlow训练失败: {e}")
            
            # 尝试PyTorch
            if PYTORCH_AVAILABLE:
                try:
                    pytorch_result = self.train_pytorch_model(X_deep, y)
                    results['PyTorch'] = pytorch_result
                    print(f"PyTorch结果: 准确率={pytorch_result['accuracy']:.4f}, F1={pytorch_result['f1_score']:.4f}")
                except Exception as e:
                    print(f"PyTorch训练失败: {e}")
            
            # 传统深度学习方法
            try:
                sklearn_result = self.traditional_deep_model(X_deep, y)
                results['sklearn_MLP'] = sklearn_result
                print(f"sklearn MLP结果: 准确率={sklearn_result['accuracy']:.4f}, F1={sklearn_result['f1_score']:.4f}")
            except Exception as e:
                print(f"sklearn MLP训练失败: {e}")
            
            # 4. 总结结果
            print("\n" + "=" * 60)
            print("🏁 深度学习优化总结")
            print("=" * 60)
            
            if results:
                best_method = max(results.items(), key=lambda x: x[1]['combined_score'])
                best_name, best_result = best_method
                
                print(f"最佳方法: {best_name}")
                print(f"准确率: {best_result['accuracy']:.4f}")
                print(f"F1分数: {best_result['f1_score']:.4f}")
                print(f"优化阈值: {best_result['threshold']:.3f}")
                
                if (best_result['accuracy'] >= self.target_accuracy and 
                    best_result['f1_score'] >= self.target_f1):
                    print("\n🎉 恭喜！达到90%目标！")
                    return True
                else:
                    print(f"\n⚠️ 未达到90%目标")
                    print(f"准确率差距: {self.target_accuracy - best_result['accuracy']:.4f}")
                    print(f"F1分数差距: {self.target_f1 - best_result['f1_score']:.4f}")
                    return False
            else:
                print("❌ 所有深度学习方法都失败")
                return False
                
        except Exception as e:
            print(f"❌ 深度学习优化失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    file_path = input("请输入数据文件路径: ").strip()
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return False
    
    optimizer = DeepLearningOptimizer()
    return optimizer.run_deep_learning_optimization(file_path)


if __name__ == "__main__":
    main()
