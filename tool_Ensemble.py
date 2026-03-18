import pandas as pd
import numpy as np
import math
import glob
import os

# --- 核心配置 ---
# 搜索当前目录下所有符合模式的CSV文件
# 你可以手动指定文件列表，例如: input_files = ['result_1.csv', 'result_2.csv']
INPUT_FILES_PATTERN = '*.csv' 
OUTPUT_FILE = 'submission_merged_best.csv'

# 树的基础几何 (用于精确计算包围盒)
BASE_POINTS = np.array([
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
])

def load_and_clean_csv(filepath):
    """读取CSV，移除's'前缀，解析N"""
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"[跳过] 无法读取 {filepath}: {e}")
        return None
    
    # 检查列名
    required = {'id', 'x', 'y', 'deg'}
    if not required.issubset(df.columns):
        print(f"[跳过] {filepath} 缺少必要列")
        return None

    # 清洗数据 (移除 's' 并转 float)
    for col in ['x', 'y', 'deg']:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace('s', '', regex=False)
        df[col] = df[col].astype(float)
        
    # 解析 N (从 id "005_0" -> 5)
    # 假设 id 格式固定为 NNN_idx
    try:
        df['N'] = df['id'].apply(lambda x: int(x.split('_')[0]))
    except:
        print(f"[跳过] {filepath} ID格式不正确")
        return None
        
    return df

def calculate_exact_side(group):
    """计算一组树的精确正方形边长"""
    # 准备数据 (N_trees, 3) -> x, y, deg
    x = group['x'].values
    y = group['y'].values
    deg = group['deg'].values
    
    # 角度转弧度
    rad = np.radians(deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    
    # 旋转矩阵应用 (Vectorized)
    # 树的顶点 (15, 2)
    # 我们需要对每一棵树进行 (Base @ Rot) + Trans
    
    # 初始化极值
    min_x, max_x = float('inf'), float('-inf')
    min_y, max_y = float('inf'), float('-inf')
    
    for i in range(len(group)):
        # 旋转矩阵 for tree i
        R = np.array([[cos_a[i], -sin_a[i]], [sin_a[i], cos_a[i]]])
        
        # 变换顶点
        # (15, 2) . (2, 2) + (2,)
        trans_pts = BASE_POINTS @ R.T + np.array([x[i], y[i]])
        
        # 更新全局极值
        min_x = min(min_x, trans_pts[:,0].min())
        max_x = max(max_x, trans_pts[:,0].max())
        min_y = min(min_y, trans_pts[:,1].min())
        max_y = max(max_y, trans_pts[:,1].max())
        
    width = max_x - min_x
    height = max_y - min_y
    return max(width, height)

def merge_csvs():
    # 1. 获取文件列表
    files = glob.glob(INPUT_FILES_PATTERN)
    # 排除之前的合并结果，防止自循环
    if OUTPUT_FILE in files:
        files.remove(OUTPUT_FILE)
        
    if not files:
        print("当前目录下没有找到CSV文件。")
        return

    print(f"找到 {len(files)} 个文件: {files}")
    
    # 2. 初始化最佳记录容器
    # best_results[n] = {'side': float, 'data': DataFrame, 'source': str}
    best_results = {}
    
    # 3. 遍历每个文件
    for f in files:
        print(f"正在分析: {f} ...")
        df = load_and_clean_csv(f)
        if df is None: continue
        
        # 按 N 分组
        grouped = df.groupby('N')
        
        for n, group in grouped:
            # 计算这一组的实际边长
            current_side = calculate_exact_side(group)
            
            # 如果是该 N 的第一个结果，或者比现有结果更好
            if n not in best_results or current_side < best_results[n]['side']:
                # 浮点数比较，加一点容差避免微小差异导致的抖动
                if n in best_results:
                    diff = best_results[n]['side'] - current_side
                    if diff < 1e-9: continue # 忽略极小差异
                
                best_results[n] = {
                    'side': current_side,
                    'data': group.copy(), # 复制数据以防覆盖
                    'source': f
                }

    # 4. 生成合并报告和最终数据
    print("\n" + "="*50)
    print(f"{'N':<5} | {'最佳边长':<10} | {'得分贡献':<10} | {'来源文件'}")
    print("-" * 50)
    
    final_rows = []
    total_score = 0
    missing_ns = []
    
    # 遍历 1 到 200 (假设目标是200)
    max_n = max(best_results.keys()) if best_results else 0
    
    for n in range(1, 201):
        if n not in best_results:
            missing_ns.append(n)
            continue
            
        res = best_results[n]
        side = res['side']
        score_contrib = (side ** 2) / n
        total_score += score_contrib
        source = res['source']
        
        # 打印日志 (只打印部分或来源变更的)
        if n <= 5 or n % 50 == 0:
            print(f"{n:<5} | {side:<10.4f} | {score_contrib:<10.4f} | {source}")
        
        # 添加到最终列表
        # 必须保持原始列顺序并格式化
        group = res['data']
        for _, row in group.iterrows():
            final_rows.append({
                'id': row['id'],
                'x': row['x'],
                'y': row['y'],
                'deg': row['deg']
            })
            
    print("-" * 50)
    print(f"最终合并得分 (Score): {total_score:.4f}")
    if missing_ns:
        print(f"警告: 缺少以下 N 的数据: {missing_ns}")
    
    # 5. 导出 CSV
    if final_rows:
        result_df = pd.DataFrame(final_rows)
        # 排序: 先按 id 排序 (假设id格式 001_0 这种字符串排序是正确的)
        result_df.sort_values('id', inplace=True)
        
        # 格式化回 's' 前缀
        for col in ['x', 'y', 'deg']:
            result_df[col] = result_df[col].apply(lambda x: f"s{float(x):.6f}")
            
        result_df.to_csv(OUTPUT_FILE, index=False)
        print(f"\n最佳方案已合并至: {OUTPUT_FILE}")
    else:
        print("\n没有有效数据可合并。")

if __name__ == "__main__":
    merge_csvs()