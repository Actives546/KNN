import matplotlib.pyplot as plt
import seaborn as sns

def plot_k_accuracy_curve(k_values, mean_scores, best_k, best_score, save_path='knn_k_accuracy_curve.png'):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, mean_scores, marker='o', linestyle='--', color='b', label='平均准确率')
    plt.scatter([best_k], [best_score], color='red', s=150, zorder=5, 
                label=f'最佳K值: K={best_k}')
    plt.annotate(f'准确率: {best_score:.4f}', 
                 xy=(best_k, best_score), 
                 xytext=(best_k + 1, best_score - 0.02),
                 fontsize=12,
                 color='red',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    
    plt.xlabel('K值（近邻数量）', fontsize=12)
    plt.ylabel('交叉验证平均准确率', fontsize=12)
    plt.title('K值与交叉验证准确率关系曲线图', fontsize=14, fontweight='bold')
    plt.xticks(range(min(k_values), max(k_values)+1, 2), fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"K值-准确率曲线已保存到: {save_path}")

def plot_confusion_matrix_heatmap(conf_matrix, target_names, save_path='confusion_matrix_heatmap.png'):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        conf_matrix, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        cbar=True,
        cbar_kws={'label': '样本数量', 'shrink': 0.8},
        xticklabels=target_names,
        yticklabels=target_names,
        annot_kws={'size': 14, 'weight': 'bold'},
        linewidths=0.5,
        linecolor='white'
    )
    
    plt.xlabel('预测标签', fontsize=14, fontweight='bold')
    plt.ylabel('真实标签', fontsize=14, fontweight='bold')
    plt.title('混淆矩阵热力图', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('样本数量', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"混淆矩阵热力图已保存到: {save_path}")
