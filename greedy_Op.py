import math
import csv
import time
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union

# --- 极值配置 ---
N_TREES_MAX = 200
# 缩回到极限精度
SAFETY_BUFFER = 0.0001
# 角度扫描步长 (晶格优化用)
LATTICE_ANGLE_STEP = 0.05
# 整体旋转扫描步长 (越小越准)
GLOBAL_ROTATION_STEP = 1.0 

# 基础几何 (15, 2)
BASE_POINTS = np.array([
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
])

class ChristmasTree:
    def __init__(self, x, y, angle):
        self.x, self.y, self.angle = x, y, angle
        poly = Polygon(BASE_POINTS)
        poly = affinity.rotate(poly, angle, origin=(0, 0))
        self.polygon = affinity.translate(poly, xoff=x, yoff=y)

# --- 1. 高性能碰撞检测 ---
def find_safe_dist(fixed_obs, moving_func, vec, min_d, max_d):
    low, high, best = min_d, max_d, max_d
    for _ in range(15):
        mid = (low + high) / 2
        dx, dy = vec[0] * mid, vec[1] * mid
        test = affinity.translate(moving_func(), xoff=dx, yoff=dy)
        # 快速包围盒剔除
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

# --- 2. 晶格参数优化 (只跑一次) ---
def optimize_lattice():
    print("正在计算极致紧密的晶格参数...")
    min_area = float('inf')
    best_ang, best_p = 0, None
    
    # 扫描 20.0 - 23.0 度
    for ang in np.arange(20.0, 23.0, LATTICE_ANGLE_STEP):
        rad = math.radians(ang)
        t1 = ChristmasTree(0,0,ang)
        t2_ang = ang + 180
        
        # 优化 T2 位置
        best_t2, min_w = None, float('inf')
        t2_base = ChristmasTree(0,0,t2_ang).polygon
        for ly in np.linspace(0.2, 1.0, 10):
            bx, by = -ly*math.sin(rad), ly*math.cos(rad)
            d = find_safe_dist(t1.polygon, lambda: affinity.translate(t2_base, xoff=bx, yoff=by), (1,0), 0, 1.5)
            if d < min_w: min_w, best_t2 = d, (bx+d, by)
        
        if not best_t2: continue
        t2 = ChristmasTree(*best_t2, t2_ang)
        cell = unary_union([t1.polygon, t2.polygon])
        
        # 优化行宽
        sx = find_safe_dist(cell, lambda: cell, (1,0), 0.1, 2.0)
        
        # 优化行高 (带虚拟地板)
        floor = unary_union([affinity.translate(cell, -sx, 0), cell, affinity.translate(cell, sx, 0)])
        min_h, best_sh = float('inf'), 0
        for sh in np.linspace(0, sx, 8):
            h = find_safe_dist(floor, lambda: affinity.translate(cell, sh, 0), (0,1), 0.2, 2.0)
            if h < min_h: min_h, best_sh = h, sh
            
        area = sx * min_h
        if area < min_area:
            min_area, best_ang, best_p = area, ang, (best_t2, (sx,0), (best_sh, min_h))
            
    print(f"晶格锁定: 角度 {best_ang:.2f}°, 面积 {min_area:.4f}")
    return best_ang, best_p

# --- 3. 整体旋转优化 (核心提分点) ---
def optimize_cluster_rotation(trees):
    """
    将树群整体旋转 0-90 度，寻找最小正方形包围盒。
    计算纯向量化，速度极快。
    """
    if not trees: return trees, 0
    
    # 提取中心
    xs = np.array([t['x'] for t in trees])
    ys = np.array([t['y'] for t in trees])
    cx, cy = np.mean(xs), np.mean(ys)
    
    # 准备顶点数据 (N, 15, 2)
    # 预先计算每棵树自身的旋转后顶点，相对 (0,0)
    local_verts = []
    for t in trees:
        rad = math.radians(t['angle'])
        c, s = math.cos(rad), math.sin(rad)
        R = np.array([[c, -s], [s, c]])
        # 树的顶点 (15, 2)
        v = BASE_POINTS @ R.T 
        # 加上树相对于群中心的偏移
        v[:, 0] += (t['x'] - cx)
        v[:, 1] += (t['y'] - cy)
        local_verts.append(v)
    
    # 合并成一个大数组 (N*15, 2)
    all_verts_local = np.vstack(local_verts)
    
    best_size = float('inf')
    best_rot = 0
    
    # 扫描整体旋转 0 - 90 度
    for deg in np.arange(0, 91, GLOBAL_ROTATION_STEP):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        
        # 旋转所有点: x' = x*c - y*s, y' = x*s + y*c
        rx = all_verts_local[:, 0] * c - all_verts_local[:, 1] * s
        ry = all_verts_local[:, 0] * s + all_verts_local[:, 1] * c
        
        w = rx.max() - rx.min()
        h = ry.max() - ry.min()
        size = max(w, h)
        
        if size < best_size:
            best_size = size
            best_rot = deg
            
    # 应用最佳旋转
    final_trees = []
    rad = math.radians(best_rot)
    c, s = math.cos(rad), math.sin(rad)
    
    for t in trees:
        # 旋转中心点
        rel_x, rel_y = t['x'] - cx, t['y'] - cy
        new_x = rel_x * c - rel_y * s + cx
        new_y = rel_x * s + rel_y * c + cy
        final_trees.append({
            'x': new_x,
            'y': new_y,
            'angle': t['angle'] + best_rot
        })
        
    return final_trees, best_size

# --- 4. 全拓扑遍历求解器 ---
def solve_n_bruteforce(n, angle, params):
    u, v1, v2 = params
    t2_ang = angle + 180
    
    # 理论面积估算
    # 1. 估算最小正方形边长
    # 2. 估算能容纳的列数范围
    # 3. 暴力遍历 长宽比
    
    # 对于 N=1..50，我们几乎遍历所有可能的单行/双行排列
    # 对于 N=200，我们只遍历接近正方形的比例
    
    best_global_size = float('inf')
    best_global_trees = []
    
    # 确定搜索的列数范围
    # 最小 1 列 (竖长条)，最大 N 列 (横长条)
    # 但为了效率，当 N 很大时，不需要搜极端长条
    if n < 30:
        col_range = range(1, n + 1)
    else:
        # 估算大概列数
        est_cols = int(math.sqrt(n/2 * (v2[1]/v1[0]))) 
        col_range = range(max(1, est_cols - 15), est_cols + 16)
        
    for cols in col_range:
        rows = math.ceil((n/2)/cols)
        
        # 生成基础网格
        raw_trees = []
        count = 0
        for r in range(rows):
            for c in range(cols):
                if count >= n: break
                bx, by = c*v1[0] + r*v2[0], c*v1[1] + r*v2[1]
                raw_trees.append({'x': bx, 'y': by, 'angle': angle})
                count += 1
                if count >= n: break
                raw_trees.append({'x': bx+u[0], 'y': by+u[1], 'angle': t2_ang})
                count += 1
        
        # 关键步骤：整体旋转扫描
        # 将这个长方形/不规则形状旋转，看能不能塞进更小的正方形
        rotated_trees, size = optimize_cluster_rotation(raw_trees)
        
        if size < best_global_size:
            best_global_size = size
            best_global_trees = rotated_trees
            
    return best_global_trees, best_global_size

# --- 主程序 ---
def main():
    angle, params = optimize_lattice()
    
    results = []
    scores = []
    
    print(f"\n{'N':<5} | {'边长':<10} | {'得分贡献':<10}")
    print("-" * 35)
    
    start = time.time()
    
    for n in range(1, N_TREES_MAX + 1):
        trees, size = solve_n_bruteforce(n, angle, params)
        
        # 记录得分
        score = (size ** 2) / n
        scores.append(score)
        
        # 归一化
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
    df.to_csv('submission_bruteforce_rot.csv')
    print("文件已生成: submission_bruteforce_rot.csv")

if __name__ == "__main__":
    main()
    
    # 最终预测总分: 81.7703