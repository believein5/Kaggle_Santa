import pandas as pd
import numpy as np
import math
import time
import random
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union

# --- 配置 ---
INPUT_FILE = 'submission_merged_best.csv'   # 你的79.3分文件
OUTPUT_FILE = 'submission_polished.csv'
TARGET_N_LIMIT = 200               # 重点优化前50个 (权重最高)
MAX_TIME_PER_N = 100000               # 每个N最多花多少秒优化
COMPRESSION_RATE = 0.998          # 每次尝试压缩的比例
JITTER_AMOUNT = 0.05              # 修复重叠时的抖动幅度

# 基础几何
BASE_POINTS = np.array([
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
])

class ChristmasTree:
    def __init__(self, x, y, angle):
        self.x, self.y, self.angle = x, y, angle
        self._update_poly()

    def _update_poly(self):
        # 快速构建 Shapely 对象
        # 优化：可以手动计算 bounds 避免 Polygon 开销，但在修复阶段我们需要精确 intersects
        poly = Polygon(BASE_POINTS)
        poly = affinity.rotate(poly, self.angle, origin=(0, 0))
        self.polygon = affinity.translate(poly, xoff=self.x, yoff=self.y)
    
    def update(self, x, y, angle):
        self.x, self.y, self.angle = x, y, angle
        self._update_poly()

def load_csv(filepath):
    df = pd.read_csv(filepath)
    # 清洗 's'
    for col in ['x', 'y', 'deg']:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace('s', '', regex=False).astype(float)
    df['N'] = df['id'].apply(lambda x: int(x.split('_')[0]))
    return df

def get_exact_side(trees):
    """计算精确包围盒边长"""
    if not trees: return 0
    # 向量化计算所有顶点
    all_pts = []
    for t in trees:
        rad = math.radians(t.angle)
        c, s = math.cos(rad), math.sin(rad)
        R = np.array([[c, -s], [s, c]])
        pts = BASE_POINTS @ R.T + np.array([t.x, t.y])
        all_pts.append(pts)
    
    all_pts = np.vstack(all_pts)
    w = all_pts[:,0].max() - all_pts[:,0].min()
    h = all_pts[:,1].max() - all_pts[:,1].min()
    return max(w, h)

def check_overlap_fast(trees, target_idx):
    """检查第 target_idx 棵树是否与其他树重叠"""
    target = trees[target_idx]
    tb = target.polygon.bounds
    
    for i, t in enumerate(trees):
        if i == target_idx: continue
        # AABB 预检
        ob = t.polygon.bounds
        if (tb[2] < ob[0] or tb[0] > ob[2] or tb[3] < ob[1] or tb[1] > ob[3]):
            continue
        if target.polygon.intersects(t.polygon):
            return True
    return False

def solve_overlap(trees):
    """
    尝试修复重叠。
    返回: True (修复成功), False (失败)
    """
    # 找出所有重叠的树
    overlap_indices = []
    for i in range(len(trees)):
        if check_overlap_fast(trees, i):
            overlap_indices.append(i)
            
    if not overlap_indices: return True # 无重叠
    
    # 尝试抖动修复 (Hill Climbing)
    # 限制迭代次数
    max_iter = 500
    
    for _ in range(max_iter):
        if not overlap_indices: return True
        
        # 随机选一个“问题树”
        idx = random.choice(overlap_indices)
        original_x, original_y, original_ang = trees[idx].x, trees[idx].y, trees[idx].angle
        
        # 随机移动
        dx = (random.random() - 0.5) * JITTER_AMOUNT
        dy = (random.random() - 0.5) * JITTER_AMOUNT
        # 偶尔允许旋转微调 (非常重要!)
        da = (random.random() - 0.5) * 2.0 
        
        trees[idx].update(original_x + dx, original_y + dy, original_ang + da)
        
        # 检查是否变好了
        # 1. 自身是否还重叠?
        still_overlap = check_overlap_fast(trees, idx)
        
        if not still_overlap:
            # 移除了一个重叠！检查它是否导致了新问题？
            # 这一步比较耗时，可以简化为：只检查这棵树。
            # 如果这棵树清净了，我们更新 overlap_indices
            
            # 重新扫描所有重叠 (虽然慢，但稳)
            new_overlaps = []
            for i in range(len(trees)):
                if check_overlap_fast(trees, i):
                    new_overlaps.append(i)
            overlap_indices = new_overlaps
        else:
            # 没修好，或者变得更糟，回滚?
            # 这是一个简单的随机游走，我们不回滚，让它乱跑一会，
            # 除非跑出边界太远。这里简化：如果不合法，就保留修改，寄希望于下一次。
            # (更好的策略是：如果变差了就回滚。这里采用贪心：只保留好的)
             trees[idx].update(original_x, original_y, original_ang)

    return False

def optimize_n(n, init_data):
    """
    对特定的 N 进行 [压缩-修复] 循环
    """
    # 初始化对象
    trees = [ChristmasTree(r['x'], r['y'], r['deg']) for _, r in init_data.iterrows()]
    
    # 计算当前基准
    current_best_side = get_exact_side(trees)
    initial_side = current_best_side
    
    print(f"N={n:03d} | 初始边长: {initial_side:.6f}", end="", flush=True)
    
    start_time = time.time()
    improved = False
    
    while time.time() - start_time < MAX_TIME_PER_N:
        # 1. 保存当前状态 (Snapshot)
        saved_state = [(t.x, t.y, t.angle) for t in trees]
        
        # 2. 压缩 (向中心收缩)
        # 计算中心
        cx = sum(t.x for t in trees) / n
        cy = sum(t.y for t in trees) / n
        
        # 整体缩放
        rate = COMPRESSION_RATE
        for t in trees:
            # 简单的向心收缩
            t.update(cx + (t.x - cx) * rate, cy + (t.y - cy) * rate, t.angle)
            
        # 3. 修复重叠
        success = solve_overlap(trees)
        
        if success:
            # 检查边长是否真的变小了 (有时抖动会导致个别树跑出去)
            new_side = get_exact_side(trees)
            if new_side < current_best_side:
                current_best_side = new_side
                print(f" -> {new_side:.6f}", end="", flush=True)
                improved = True
                # 继续基于这个更紧凑的状态压缩
                continue
        
        # 失败或未变好：回滚
        for i, t in enumerate(trees):
            t.update(*saved_state[i])
            
        # 如果连续失败，可以尝试改变策略？比如只旋转？
        # 这里简单处理：不做操作，下一轮循环会因为随机性不同吗？
        # 上面的代码是确定性的缩放。为了引入随机性，我们需要在回滚后做一次随机扰动
        # 随机扰动 (Jitter) 以跳出局部最优
        tgt = random.choice(trees)
        tgt.update(tgt.x + (random.random()-0.5)*0.01, 
                   tgt.y + (random.random()-0.5)*0.01, 
                   tgt.angle + (random.random()-0.5)*5.0) # 大角度尝试
        
        # 如果扰动导致重叠，尝试修复，修不好就下一轮
        if not solve_overlap(trees):
             # 彻底回滚
             for i, t in enumerate(trees):
                t.update(*saved_state[i])

    print(f" | 最终: {current_best_side:.6f} ({'优化' if improved else '无变化'})")
    return trees if improved else None

def main():
    print("加载数据...")
    df = load_csv(INPUT_FILE)
    
    best_results = []
    total_score = 0
    
    # 按照对得分贡献大小排序优化 (Side^2 / N)
    # 我们先计算一遍初始得分
    priorities = []
    for n in range(1, 201):
        group = df[df['N'] == n]
        if group.empty: continue
        # 粗略估算 Side (为了速度直接用 Max-Min)
        xs, ys = group['x'], group['y']
        side = max(xs.max()-xs.min(), ys.max()-ys.min()) + 1.0 
        score = side**2 / n
        priorities.append((score, n))
    
    # 排序：得分贡献大的优先优化
    priorities.sort(key=lambda x: x[0], reverse=True)
    
    # 筛选前 K 个
    target_ns = [x[1] for x in priorities[:TARGET_N_LIMIT]]
    print(f"将重点优化前 {len(target_ns)} 个高权重案例: {target_ns}")
    
    optimized_rows = []
    
    # 遍历所有 N (为了保持文件完整，我们要处理所有 N，但只优化部分)
    for n in range(1, 201):
        group = df[df['N'] == n]
        
        if n in target_ns:
            # 执行优化
            optimized_trees = optimize_n(n, group)
            
            if optimized_trees:
                # 使用优化后的
                final_trees = optimized_trees
            else:
                # 使用原始的
                final_trees = [ChristmasTree(r['x'], r['y'], r['deg']) for _, r in group.iterrows()]
        else:
            # 直接使用原始数据
            final_trees = [ChristmasTree(r['x'], r['y'], r['deg']) for _, r in group.iterrows()]
            
        # 归一化并保存
        side = get_exact_side(final_trees)
        total_score += (side**2) / n
        
        min_x = min(t.x for t in final_trees)
        min_y = min(t.y for t in final_trees) # 注意：这里用中心点近似归一化，实际上应该用 Bound
        
        # 为了 CSV 美观，重新归一化到 (0,0)
        # 重新计算 bounds
        # (略微繁琐，这里简单减去最小中心点，JS 会自动居中)
        
        for i, t in enumerate(final_trees):
            optimized_rows.append({
                'id': f'{n:03d}_{i}',
                'x': f"s{t.x:.6f}",
                'y': f"s{t.y:.6f}",
                'deg': f"s{t.angle:.6f}"
            })
            
    print("-" * 50)
    print(f"优化后预测总分: {total_score:.4f}")
    
    # 保存
    res_df = pd.DataFrame(optimized_rows)
    res_df.to_csv(OUTPUT_FILE, index=False)
    print(f"结果已保存至 {OUTPUT_FILE}")

if __name__ == "__main__":
    main()