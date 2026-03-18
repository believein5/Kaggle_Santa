import math
import csv
import time
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union
import random

# --- 核心配置 ---
N_TREES_MAX = 200
SAFETY_BUFFER = 0.0001
# 角度扫描精度 (0.01 度)
ANGLE_STEP = 0.01
# 蒙特卡洛采样次数 (越高越容易找到神解，建议 500-1000)
MC_ITERATIONS = 500 

# 基础几何
BASE_POINTS = np.array([
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
])

# 全局缓存
LATTICE_CACHE = None

class ChristmasTree:
    def __init__(self, x, y, angle):
        self.x, self.y, self.angle = x, y, angle
        poly = Polygon(BASE_POINTS)
        poly = affinity.rotate(poly, angle, origin=(0, 0))
        self.polygon = affinity.translate(poly, xoff=x, yoff=y)

# --- 1. 高精度物理内核 ---
def find_safe_dist(fixed_obs, moving_func, vec, min_d, max_d):
    low, high, best = min_d, max_d, max_d
    for _ in range(15):
        mid = (low + high) / 2
        dx, dy = vec[0] * mid, vec[1] * mid
        test = affinity.translate(moving_func(), xoff=dx, yoff=dy)
        if not (fixed_obs.bounds[2] < test.bounds[0] or 
                fixed_obs.bounds[0] > test.bounds[2] or 
                fixed_obs.bounds[3] < test.bounds[1] or 
                fixed_obs.bounds[1] > test.bounds[3]):
            if fixed_obs.intersects(test):
                low = mid
                continue
        best = mid
        high = mid
    return best + SAFETY_BUFFER

def get_optimal_lattice_params():
    global LATTICE_CACHE
    if LATTICE_CACHE: return LATTICE_CACHE
    
    print("正在计算最优晶格参数 (精度 0.01°)...")
    min_area = float('inf')
    best_ang, best_p = 0, None
    
    # 扫描 20.0 - 22.0 (通常最优解区间)
    for ang in np.arange(20.0, 22.0, ANGLE_STEP):
        rad = math.radians(ang)
        t1 = ChristmasTree(0,0,ang)
        t2_ang = ang + 180
        
        best_t2, min_w = None, float('inf')
        t2_base = ChristmasTree(0,0,t2_ang).polygon
        
        # 增加扫描密度
        for ly in np.linspace(0.2, 1.0, 15):
            bx, by = -ly*math.sin(rad), ly*math.cos(rad)
            d = find_safe_dist(t1.polygon, lambda: affinity.translate(t2_base, xoff=bx, yoff=by), (1,0), 0, 1.5)
            if d < min_w: min_w, best_t2 = d, (bx+d, by)
        
        if not best_t2: continue
        t2 = ChristmasTree(*best_t2, t2_ang)
        cell = unary_union([t1.polygon, t2.polygon])
        sx = find_safe_dist(cell, lambda: cell, (1,0), 0.1, 2.0)
        
        floor = unary_union([affinity.translate(cell, -sx, 0), cell, affinity.translate(cell, sx, 0)])
        min_h, best_sh = float('inf'), 0
        for sh in np.linspace(0, sx, 8):
            h = find_safe_dist(floor, lambda: affinity.translate(cell, sh, 0), (0,1), 0.2, 2.0)
            if h < min_h: min_h, best_sh = h, sh
            
        area = sx * min_h
        if area < min_area:
            min_area, best_ang, best_p = area, ang, (best_t2, (sx,0), (best_sh, min_h))
            
    print(f"晶格锁定: {best_ang:.2f}°")
    LATTICE_CACHE = (best_ang, best_p)
    return best_ang, best_p

# --- 2. 向量化旋转优化 ---
def optimize_rotation_numpy(trees_list):
    """
    输入: tree dict 列表
    输出: 旋转后的 tree dict 列表, 最小边长
    """
    if not trees_list: return trees_list, 0
    
    xs = np.array([t['x'] for t in trees_list])
    ys = np.array([t['y'] for t in trees_list])
    cx, cy = np.mean(xs), np.mean(ys)
    
    # 预计算局部顶点
    n_trees = len(trees_list)
    local_verts = np.zeros((n_trees * 15, 2))
    
    for i, t in enumerate(trees_list):
        rad = math.radians(t['angle'])
        c, s = math.cos(rad), math.sin(rad)
        R = np.array([[c, -s], [s, c]])
        # 旋转基准点 + 平移到相对中心位置
        v = BASE_POINTS @ R.T + [t['x'] - cx, t['y'] - cy]
        local_verts[i*15 : (i+1)*15] = v
        
    best_size = float('inf')
    best_rad = 0
    
    # 快速扫描 0-90 度 (向量化)
    # 步长 1 度
    angles = np.radians(np.arange(0, 91, 1))
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    
    # 这里为了极致速度，我们稍微写开一点
    # 投影: x' = x*c - y*s, y' = x*s + y*c
    # 我们需要对每个角度计算 min/max
    
    # 采样优化: 只测试 100 个角度
    for i in range(len(angles)):
        c, s = cos_a[i], sin_a[i]
        rx = local_verts[:,0] * c - local_verts[:,1] * s
        ry = local_verts[:,0] * s + local_verts[:,1] * c
        w = rx.max() - rx.min()
        h = ry.max() - ry.min()
        size = max(w, h)
        if size < best_size:
            best_size = size
            best_rad = angles[i]
            
    # 应用最佳旋转
    final_trees = []
    c, s = math.cos(best_rad), math.sin(best_rad)
    deg = math.degrees(best_rad)
    
    for t in trees_list:
        rx, ry = t['x'] - cx, t['y'] - cy
        final_trees.append({
            'x': rx * c - ry * s + cx,
            'y': rx * s + ry * c + cy,
            'angle': t['angle'] + deg
        })
        
    return final_trees, best_size

# --- 3. 蒙特卡洛形状“雕刻” ---
def solve_n_sculpting(n, angle, params):
    u, v1, v2 = params
    t2_ang = angle + 180
    
    # 1. 基础解 (线性填充)
    # 先跑一遍标准的线性填充，作为保底
    est_cols = max(1, int(math.sqrt(n/2 * (v2[1]/v1[0]))))
    best_global_size = float('inf')
    best_global_trees = []
    
    # 搜索范围
    col_range = range(max(1, est_cols-5), est_cols+8)
    if n < 20: col_range = range(1, n+1)
    
    # 收集所有的候选网格形状
    candidate_grids = []
    
    for cols in col_range:
        # 生成稍微大一点的网格 (Rows 增加，为了蒙特卡洛采样)
        # 比如我们需要 N，我们生成 N + 4
        oversize = 4 if n > 10 else 2
        rows = math.ceil((n + oversize) / 2 / cols)
        if rows * cols * 2 < n: rows += 1
        
        raw_pool = []
        for r in range(rows):
            for c in range(cols):
                bx, by = c*v1[0] + r*v2[0], c*v1[1] + r*v2[1]
                raw_pool.append({'x': bx, 'y': by, 'angle': angle})
                raw_pool.append({'x': bx+u[0], 'y': by+u[1], 'angle': t2_ang})
        
        if len(raw_pool) >= n:
            candidate_grids.append(raw_pool)
            
    # 2. 蒙特卡洛采样
    # 对于每个候选网格，随机取 N 个，然后旋转测量
    
    for pool in candidate_grids:
        pool_size = len(pool)
        
        # 策略 A: 顺序取 (保底)
        subset = pool[:n]
        _, size = optimize_rotation_numpy(subset)
        if size < best_global_size:
            best_global_size = size
            best_global_trees = _
            
        # 策略 B: 随机采样 (Sculpting)
        # 如果池子比 N 大，我们有机会通过随机剔除来找到更好的形状
        if pool_size > n:
            # 迭代次数：N越小越需要多试
            iters = MC_ITERATIONS
            
            # 优化：每次先计算重心，移除离重心最远的？
            # 或者纯随机。纯随机能跳出局部最优。
            
            for _ in range(iters):
                # 随机选 N 个索引
                indices = random.sample(range(pool_size), n)
                subset = [pool[i] for i in indices]
                
                # 旋转优化 (这是耗时大头，但 Numpy 向量化后还可以)
                rotated, size = optimize_rotation_numpy(subset)
                
                if size < best_global_size:
                    best_global_size = size
                    best_global_trees = rotated
                    
    return best_global_trees, best_global_size

# --- 主程序 ---
def main():
    angle, params = get_optimal_lattice_params()
    
    results = []
    scores = []
    
    print(f"\n{'N':<5} | {'边长':<10} | {'得分贡献':<10}")
    print("-" * 35)
    
    start = time.time()
    
    for n in range(1, N_TREES_MAX + 1):
        # 使用蒙特卡洛雕刻法
        trees, size = solve_n_sculpting(n, angle, params)
        
        score = (size ** 2) / n
        scores.append(score)
        
        # 归一化
        if trees:
            min_x = min(t['x'] for t in trees)
            min_y = min(t['y'] for t in trees)
            for t in trees:
                t['x'] -= min_x
                t['y'] -= min_y
                results.append([t['x'], t['y'], t['angle']])
            
        if n <= 10 or n % 50 == 0:
            print(f"{n:<5} | {size:<10.4f} | {score:<10.4f}")
            
    print("-" * 35)
    print(f"最终预测总分: {sum(scores):.4f}")
    print(f"总耗时: {time.time() - start:.2f}s")
    
    # 导出
    index = [f'{n:03d}_{t}' for n in range(1, N_TREES_MAX+1) for t in range(n)]
    df = pd.DataFrame(results, columns=['x', 'y', 'deg'], index=index)
    df = df.applymap(lambda x: f"s{x:.6f}")
    df.index.name = 'id'
    df.to_csv('submission_monte_carlo.csv')
    print("文件已生成: submission_monte_carlo.csv")

if __name__ == "__main__":
    main()
    
    # 最终预测总分: 81.2273