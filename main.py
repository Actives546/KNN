from data_loader import load_and_preprocess_data
from knn_model import find_best_k, train_evaluate_model
from visualization import plot_k_accuracy_curve, plot_confusion_matrix_heatmap
from collections import defaultdict

def main():
    print("=" * 60)
    print("鸢尾花数据集 KNN 分类任务")
    print("=" * 60)
    
    print("\n[步骤 1] 加载和预处理数据...")
    data = load_and_preprocess_data()
    X_train, X_test = data['X_train'], data['X_test']
    X_test_original = data['X_test_original']
    y_train, y_test = data['y_train'], data['y_test']
    target_names = data['target_names']
    scaler = data['scaler']
    feature_names = data['feature_names']
    
    print(f"训练集样本数: {X_train.shape[0]}")
    print(f"测试集样本数: {X_test.shape[0]}")
    print(f"特征维度: {X_train.shape[1]}")
    print(f"目标类别: {target_names}")
    print(f"特征名称: {feature_names}")
    
    print("\n[步骤 2] 使用交叉验证选择最佳K值 (1-20)...")
    k_results = find_best_k(X_train, y_train)
    
    print(f"各K值的交叉验证准确率:")
    for k, score in zip(k_results['k_values'], k_results['mean_scores']):
        print(f"  K={k}: {score:.4f}")
    
    print(f"\n最佳K值: {k_results['best_k']}")
    print(f"最佳交叉验证准确率: {k_results['best_score']:.4f}")
    
    print("\n[步骤 3] 绘制K值-准确率曲线图...")
    plot_k_accuracy_curve(
        k_results['k_values'], 
        k_results['mean_scores'], 
        k_results['best_k'],
        k_results['best_score']
    )
    
    print("\n[步骤 4] 使用最佳K值训练模型并在测试集上预测...")
    model_results = train_evaluate_model(
        X_train, X_test, y_train, y_test, 
        k_results['best_k'],
        target_names=target_names,
        scaler=scaler,
        X_test_original=X_test_original
    )
    
    print(f"测试集准确率: {model_results['accuracy']:.4f}")
    print(f"混淆矩阵:")
    print(model_results['confusion_matrix'])
    print(f"分错样本总数: {model_results['total_misclassified']}")
    
    print("\n[步骤 5] 详细分析分错样本...")
    misclassified_info = model_results['misclassified_info']
    
    if len(misclassified_info) > 0:
        print(f"\n分错样本详细信息 ({len(misclassified_info)} 个):")
        print("-" * 80)
        
        confusion_pairs = defaultdict(int)
        
        for i, sample in enumerate(misclassified_info, 1):
            print(f"\n[分错样本 {i}]")
            print(f"  测试集索引: {sample['index']}")
            print(f"  真实标签: {sample['true_label']} ({sample['true_name']})")
            print(f"  预测标签: {sample['pred_label']} ({sample['pred_name']})")
            print(f"  混淆类型: {sample['true_name']} → {sample['pred_name']}")
            
            if 'original_features' in sample:
                print(f"  原始特征值:")
                for name, value in zip(feature_names, sample['original_features']):
                    print(f"    - {name}: {value:.2f}")
            
            confusion_pairs[(sample['true_name'], sample['pred_name'])] += 1
        
        print("\n" + "-" * 80)
        print("混淆类型统计:")
        for (true_name, pred_name), count in confusion_pairs.items():
            print(f"  {true_name} 被错误分类为 {pred_name}: {count} 个样本")
        
        print("\n分析结论:")
        if len(confusion_pairs) == 1:
            (true_name, pred_name), count = list(confusion_pairs.items())[0]
            print(f"  所有分错样本都属于同一类型: {true_name} 被错误分类为 {pred_name}")
            print(f"  这表明这两个品种在特征空间中可能较为接近，容易混淆。")
        else:
            print(f"  存在多种混淆类型，建议进一步分析特征重要性或尝试其他模型。")
    else:
        print("\n太棒了！测试集上所有样本都被正确分类，没有分错的样本。")
    
    print("\n[步骤 6] 绘制混淆矩阵热力图...")
    plot_confusion_matrix_heatmap(
        model_results['confusion_matrix'], 
        target_names
    )
    
    print("\n" + "=" * 60)
    print("任务完成!")
    print("=" * 60)
    print("\n总结:")
    print(f"  - 最佳K值: {k_results['best_k']}")
    print(f"  - 交叉验证准确率: {k_results['best_score']:.4f}")
    print(f"  - 测试集准确率: {model_results['accuracy']:.4f}")
    print(f"  - 分错样本数: {model_results['total_misclassified']} / {X_test.shape[0]}")

if __name__ == "__main__":
    main()
