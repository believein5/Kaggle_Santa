import math
import csv
import time
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union

# --- 配置 ---
N_TREES_MAX = 200
SAFETY_BUFFER = 0.0001
# 角度扫描范围 (经验值：最优解通常在20-22度之间)
ANGLE_SCAN_START = 20.0
ANGLE_SCAN_END = 22.0
ANGLE_STEP = 0.02

# --- 1. 几何定义 (与 JS 完全一致) ---
BASE_POINTS = [
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
]
# 转为 numpy 数组以便向量化计算 (15, 2)
NP_BASE_POINTS = np.array(BASE_POINTS)

class ChristmasTree:
    def __init__(self, x, y, angle):
        self.x = x
        self.y = y
        self.angle = angle
        # 仅用于碰撞检测，不用作最终包围盒计算
        poly = Polygon(BASE_POINTS)
        poly = affinity.rotate(poly, angle, origin=(0, 0))
        self.polygon = affinity.translate(poly, xoff=x, yoff=y)

# --- 2. 碰撞检测内核 ---
def find_safe_distance_fast(fixed_obs, moving_func, vec, min_d, max_d):
    low, high, best = min_d, max_d, max_d
    for _ in range(15):
        mid = (low + high) / 2
        dx, dy = vec[0] * mid, vec[1] * mid
        test = affinity.translate(moving_func(), xoff=dx, yoff=dy)
        # 快速 AABB 预检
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
    """计算最优晶格参数 (u, v1, v2)"""
    print("正在计算物理晶格参数...")
    min_area = float('inf')
    best_ang, best_p = 0, None
    
    for ang in np.arange(ANGLE_SCAN_START, ANGLE_SCAN_END, ANGLE_STEP):
        rad = math.radians(ang)
        t1 = ChristmasTree(0,0,ang)
        t2_ang = ang + 180
        
        # 1. 优化单元 (T1 -> T2)
        best_t2, min_w = None, float('inf')
        t2_base = ChristmasTree(0,0,t2_ang).polygon
        
        # 垂直扫描寻找最佳咬合
        for ly in np.linspace(0.2, 1.0, 12):
            bx, by = -ly*math.sin(rad), ly*math.cos(rad)
            d = find_safe_distance_fast(t1.polygon, lambda: affinity.translate(t2_base, xoff=bx, yoff=by), (1,0), 0, 1.5)
            if d < min_w: min_w, best_t2 = d, (bx+d, by)
        
        if not best_t2: continue
        t2 = ChristmasTree(*best_t2, t2_ang)
        cell = unary_union([t1.polygon, t2.polygon])
        
        # 2. 优化行宽 (v1)
        sx = find_safe_distance_fast(cell, lambda: cell, (1,0), 0.1, 2.0)
        
        # 3. 优化行高 (v2) - 带虚拟地板检测
        floor = unary_union([affinity.translate(cell, -sx, 0), cell, affinity.translate(cell, sx, 0)])
        min_h, best_sh = float('inf'), 0
        for sh in np.linspace(0, sx, 8):
            h = find_safe_distance_fast(floor, lambda: affinity.translate(cell, sh, 0), (0,1), 0.2, 2.0)
            if h < min_h: min_h, best_sh = h, sh
            
        area = sx * min_h
        if area < min_area:
            min_area, best_ang, best_p = area, ang, (best_t2, (sx,0), (best_sh, min_h))
            
    print(f"晶格锁定: 角度 {best_ang:.2f}°, 面积 {min_area:.4f}")
    return best_ang, best_p

# --- 3. 精确包围盒计算 (核心修正) ---
def calculate_exact_square_side(trees, angle):
    """
    完全复刻 JS 逻辑：
    1. 旋转所有顶点
    2. 平移所有顶点
    3. 找所有顶点的 Min/Max
    """
    if not trees: return 0
    
    # 预计算旋转矩阵
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    
    # 基础顶点旋转 (15, 2)
    rotated_base_points = NP_BASE_POINTS @ rot_matrix.T # (x*cos - y*sin, x*sin + y*cos)
    
    # T2 也是同样的形状，只是多转了 180 度 (相当于 xy 取反，或者用矩阵再转)
    # 为了简单，我们对每个树单独处理，或者分批处理
    # 鉴于 N 较小 (200)，直接遍历计算也很快
    
    min_x, min_y = float('inf'), float('inf')
    max_x, max_y = float('-inf'), float('-inf')
    
    for t in trees:
        # 当前树的旋转矩阵
        t_rad = math.radians(t['angle'])
        t_cos, t_sin = math.cos(t_rad), math.sin(t_rad)
        
        # 旋转
        # x' = x*cos - y*sin
        # y' = x*sin + y*cos
        # 这里手动算比调库快
        rx = NP_BASE_POINTS[:, 0] * t_cos - NP_BASE_POINTS[:, 1] * t_sin
        ry = NP_BASE_POINTS[:, 0] * t_sin + NP_BASE_POINTS[:, 1] * t_cos
        
        # 平移
        fx = rx + t['x']
        fy = ry + t['y']
        
        # 更新全局极值
        min_x = min(min_x, fx.min())
        max_x = max(max_x, fx.max())
        min_y = min(min_y, fy.min())
        max_y = max(max_y, fy.max())
        
    width = max_x - min_x
    height = max_y - min_y
    return max(width, height)

# --- 4. 暴力长宽比搜索 (Linear Scan) ---
def solve_exact_linear(n_trees, angle, params):
    u, v1, v2 = params
    t2_ang = angle + 180
    
    best_size = float('inf')
    best_trees = []
    
    # 估算大致的合理列数，减少计算量，但范围要给够
    # 一个单元 (2树) 面积约 0.4
    # 总面积 N*0.2
    # 边长 sqrt(N*0.2)
    # v1[0] 约 0.35
    est_cols = int(math.sqrt(n_trees * 0.2) / 0.35)
    
    # 搜索范围：从极窄到极宽。
    # 对于 N=200，est_cols 约 18。搜索 1 到 50 足够覆盖所有极值。
    # 对于小 N，全覆盖。
    search_min = 1
    search_max = min(n_trees, est_cols + 20)
    
    for cols in range(search_min, search_max + 1):
        rows = math.ceil((n_trees/2)/cols)
        
        # 生成网格
        current_trees = []
        count = 0
        for r in range(rows):
            for c in range(cols):
                if count >= n_trees: break
                
                bx, by = c*v1[0] + r*v2[0], c*v1[1] + r*v2[1]
                
                # T1
                current_trees.append({'x': bx, 'y': by, 'angle': angle})
                count += 1
                if count >= n_trees: break
                
                # T2
                current_trees.append({'x': bx+u[0], 'y': by+u[1], 'angle': t2_ang})
                count += 1
        
        # 计算精确边长
        size = calculate_exact_square_side(current_trees, angle)
        
        if size < best_size:
            best_size = size
            best_trees = current_trees
            
    return best_trees, best_size

# --- 主程序 ---
def main():
    angle, params = get_optimal_lattice_params()
    
    results = []
    print(f"\n{'N':<5} | {'边长':<10}")
    print("-" * 20)
    
    start_time = time.time()
    
    for n in range(1, N_TREES_MAX + 1):
        # 使用修正后的线性扫描策略
        trees, size = solve_exact_linear(n, angle, params)
        
        # 归一化坐标
        if trees:
            min_x = min(t['x'] for t in trees)
            min_y = min(t['y'] for t in trees)
            for t in trees:
                t['x'] -= min_x
                t['y'] -= min_y
                results.append([t['x'], t['y'], t['angle']])
        
        # 每10个打印一次进度
        if n % 10 == 0 or n == N_TREES_MAX:
            print(f"{n:<5} | {size:.4f}")

    print(f"\n总耗时: {time.time() - start_time:.2f}s")
    
    # 导出
    if results:
        index = [f'{n:03d}_{t}' for n in range(1, N_TREES_MAX+1) for t in range(n)]
        df = pd.DataFrame(results, columns=['x', 'y', 'deg'], index=index)
        df = df.applymap(lambda x: f"s{x:.6f}")
        df.index.name = 'id'
        df.to_csv('submission_8265.csv')
        print("文件已生成: submission_8265.csv")

if __name__ == "__main__":
    main()
    
# 82.65