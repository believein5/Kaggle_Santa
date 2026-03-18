import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle
import numpy as np
import math

# --- 配置 ---
CSV_FILE = 'submission_merged_best.csv'  # 你的文件名
SHOW_N = 99                               # 你想查看的树数量 (设为 None 则只看统计图)

# 树的基础形状 (与求解器一致)
BASE_POINTS = np.array([
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
])

def load_data(filepath):
    """读取并清洗数据，移除 's' 前缀"""
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {filepath}")
        return None

    # 清洗数据：移除 's' 并转为 float
    cols = ['x', 'y', 'deg']
    for col in cols:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace('s', '').astype(float)
    
    # 从 id 解析 N (例如 "005_2" -> N=5)
    # 假设 id 格式为 "NNN_idx"
    df['N'] = df['id'].apply(lambda x: int(x.split('_')[0]))
    return df

def get_transformed_points(row):
    """计算单棵树旋转平移后的顶点"""
    x, y, deg = row['x'], row['y'], row['deg']
    rad = math.radians(deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    
    # 旋转矩阵
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    
    # 变换: 旋转 + 平移
    transformed = (BASE_POINTS @ R.T) + np.array([x, y])
    return transformed

def calculate_exact_bounds(subset_df):
    """计算精确包围盒"""
    min_x, max_x = float('inf'), float('-inf')
    min_y, max_y = float('inf'), float('-inf')
    
    for _, row in subset_df.iterrows():
        pts = get_transformed_points(row)
        min_x = min(min_x, pts[:,0].min())
        max_x = max(max_x, pts[:,0].max())
        min_y = min(min_y, pts[:,1].min())
        max_y = max(max_y, pts[:,1].max())
        
    width = max_x - min_x
    height = max_y - min_y
    side = max(width, height)
    
    # 盒子中心
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    
    return side, cx, cy

def plot_single_n(df, n):
    """绘制特定 N 的排列图"""
    subset = df[df['N'] == n]
    if subset.empty:
        print(f"没有找到 N={n} 的数据")
        return

    side, cx, cy = calculate_exact_bounds(subset)
    score_contrib = (side**2) / n
    
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor('#f9f9f9')
    
    # 绘制每一棵树
    for _, row in subset.iterrows():
        pts = get_transformed_points(row)
        poly = MplPolygon(pts, closed=True, facecolor='#2E8B57', edgecolor='black', alpha=0.8, linewidth=0.5)
        ax.add_patch(poly)
        
        # 标出第一棵树（通常是正向基准）
        if row.name == subset.index[0]:
             poly.set_facecolor('#4169E1') # 蓝色
    
    # 绘制红色正方形包围盒
    rect = Rectangle((cx - side/2, cy - side/2), side, side, 
                     linewidth=3, edgecolor='red', facecolor='none', linestyle='--')
    ax.add_patch(rect)
    
    # 设置显示范围
    margin = 1.0
    ax.set_xlim(cx - side/2 - margin, cx + side/2 + margin)
    ax.set_ylim(cy - side/2 - margin, cy + side/2 + margin)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.title(f"Tree Visualization (N={n})\nSquare Side: {side:.4f} | Score Contrib: {score_contrib:.4f}", fontsize=14)
    plt.tight_layout()
    plt.show()

def analyze_performance(df):
    """绘制性能分析图表"""
    ns = df['N'].unique()
    ns.sort()
    
    sides = []
    scores = []
    
    for n in ns:
        subset = df[df['N'] == n]
        side, _, _ = calculate_exact_bounds(subset)
        sides.append(side)
        scores.append((side**2) / n)
        
    total_score = sum(scores)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 图1：边长随 N 的变化
    ax1.plot(ns, sides, 'b-', marker='.', markersize=2)
    ax1.set_title('Square Side Length vs. N')
    ax1.set_ylabel('Side Length')
    ax1.grid(True, alpha=0.3)
    
    # 理论拟合线 (Side ≈ sqrt(N * unit_area))
    # 假设填充率恒定，Side 应该随 sqrt(N) 增长
    sqrt_n = np.sqrt(ns)
    # 简单的线性拟合找出系数
    k = np.polyfit(sqrt_n, sides, 1)[0]
    ax1.plot(ns, k * sqrt_n, 'r--', label=f'Theoretical Trend (sqrt)', alpha=0.5)
    ax1.legend()

    # 图2：得分贡献 (Side^2 / N) 随 N 的变化
    # 我们希望这个值尽可能小且平稳
    ax2.plot(ns, scores, 'g-', marker='.', markersize=2)
    ax2.set_title(f'Score Contribution (Side^2 / N) vs. N | Total Score: {total_score:.2f}')
    ax2.set_xlabel('Number of Trees (N)')
    ax2.set_ylabel('Score Contribution')
    ax2.grid(True, alpha=0.3)
    
    # 标出表现最差的几个点（峰值）
    scores_np = np.array(scores)
    bad_indices = np.argsort(scores_np)[-5:] # 取最大的5个
    for idx in bad_indices:
        ax2.annotate(f"N={ns[idx]}\n{scores[idx]:.2f}", 
                     (ns[idx], scores[idx]), 
                     textcoords="offset points", xytext=(0,10), ha='center', color='red')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    df = load_data(CSV_FILE)
    if df is not None:
        # 1. 性能分析（找出哪些 N 需要优化）
        analyze_performance(df)
        
        # 2. 单个可视化
        if SHOW_N:
            plot_single_n(df, SHOW_N)