from data_loader import load_and_preprocess_data
from knn_model import find_best_k, train_evaluate_model
from visualization import plot_k_accuracy_curve, plot_confusion_matrix_heatmap

def main():
    print("=" * 60)
    print("鸢尾花数据集 KNN 分类任务")
    print("=" * 60)
    
    print("\n[步骤 1] 加载和预处理数据...")
    data = load_and_preprocess_data()
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    target_names = data['target_names']
    
    print(f"训练集样本数: {X_train.shape[0]}")
    print(f"测试集样本数: {X_test.shape[0]}")
    print(f"特征维度: {X_train.shape[1]}")
    print(f"目标类别: {target_names}")
    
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
        k_results['best_k']
    )
    
    print("\n[步骤 4] 使用最佳K值训练模型并在测试集上预测...")
    model_results = train_evaluate_model(
        X_train, X_test, y_train, y_test, 
        k_results['best_k']
    )
    
    print(f"测试集准确率: {model_results['accuracy']:.4f}")
    print(f"混淆矩阵:")
    print(model_results['confusion_matrix'])
    
    print("\n[步骤 5] 绘制混淆矩阵热力图...")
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

if __name__ == "__main__":
    main()
