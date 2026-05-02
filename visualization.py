import matplotlib.pyplot as plt
import seaborn as sns

def plot_k_accuracy_curve(k_values, mean_scores, best_k, save_path='knn_k_accuracy_curve.png'):
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, mean_scores, marker='o', linestyle='--', color='b', label='Mean Accuracy')
    plt.scatter([best_k], [max(mean_scores)], color='red', s=100, zorder=5, label=f'Best K={best_k}')
    plt.xlabel('Number of Neighbors (K)')
    plt.ylabel('Cross-Validation Accuracy')
    plt.title('K-Value vs. Cross-Validation Accuracy')
    plt.xticks(range(min(k_values), max(k_values)+1, 2))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"K值-准确率曲线已保存到: {save_path}")

def plot_confusion_matrix_heatmap(conf_matrix, target_names, save_path='confusion_matrix_heatmap.png'):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        cbar=True,
        xticklabels=target_names,
        yticklabels=target_names
    )
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix Heatmap')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"混淆矩阵热力图已保存到: {save_path}")
