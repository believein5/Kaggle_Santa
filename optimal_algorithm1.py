import math
import time
import numpy as np
from shapely.geometry import Polygon
from shapely import affinity
from shapely.ops import unary_union
import pandas as pd

# --- 严格配置 ---
N_TREES = 200
SAFETY_BUFFER = 0.0001
ANGLE_STEP = 0.01
index = [f'{n:03d}_{t}' for n in range(1, 201) for t in range(n)]
cols = ['x', 'y', 'deg']

# 全局缓存
OPTIMAL_ANGLE_CACHE = None
OPTIMAL_PARAMS_CACHE = None

class ChristmasTree:
    def __init__(self, x, y, angle):
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle)
        
        # 树的几何定义 - 预先计算并缓存
        if not hasattr(ChristmasTree, 'base_points'):
            ChristmasTree.base_points = [
                (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
                (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
                (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
            ]
        
        # 创建多边形
        poly = Polygon(ChristmasTree.base_points)
        poly = affinity.rotate(poly, self.angle, origin=(0, 0))
        self.polygon = affinity.translate(poly, xoff=self.x, yoff=self.y)

def find_safe_distance_optimized(fixed_obstacle, moving_template_func, move_vec, min_d, max_d):
    """
    优化的二分搜索：减少迭代次数，使用快速碰撞检测
    """
    low = min_d
    high = max_d
    best_safe_dist = high
    
    # 减少迭代次数，从25次减少到15次
    for _ in range(15):
        mid = (low + high) / 2
        dx = move_vec[0] * mid
        dy = move_vec[1] * mid
        
        test_poly = affinity.translate(moving_template_func(), xoff=dx, yoff=dy)
        
        # 使用边界框快速检查，减少精确相交检查
        if not fixed_obstacle.bounds[2] < test_poly.bounds[0] and \
           not fixed_obstacle.bounds[0] > test_poly.bounds[2] and \
           not fixed_obstacle.bounds[3] < test_poly.bounds[1] and \
           not fixed_obstacle.bounds[1] > test_poly.bounds[3]:
            # 边界框相交，需要精确检查
            if fixed_obstacle.intersects(test_poly):
                low = mid
                continue
        
        # 安全，尝试更近
        best_safe_dist = mid
        high = mid
    
    return best_safe_dist + SAFETY_BUFFER

def optimize_lattice_strictly_fast(angle):
    """
    快速晶格优化：减少扫描点数和计算量
    """
    rad = math.radians(angle)
    t1 = ChristmasTree(0, 0, angle)
    t2_angle = angle + 180
    
    # 1. 单元内部优化 - 减少扫描点数
    best_t2_xy = None
    min_u_width = float('inf')
    
    # 减少扫描点数从30到15
    scan_offsets = np.linspace(0.2, 1.0, 15)
    
    # 预计算T2基础多边形
    t2_base_poly = ChristmasTree(0, 0, t2_angle).polygon
    
    for local_y in scan_offsets:
        bx = -local_y * math.sin(rad)
        by = local_y * math.cos(rad)
        
        def get_t2_template():
            return affinity.translate(t2_base_poly, xoff=bx, yoff=by)
        
        dist_x = find_safe_distance_optimized(t1.polygon, get_t2_template, (1, 0), 0.0, 1.5)
        
        if dist_x < min_u_width:
            min_u_width = dist_x
            best_t2_xy = (bx + dist_x, by)
            
    if best_t2_xy is None: 
        return float('inf'), None, None, None
    
    # 构建单元
    t2 = ChristmasTree(best_t2_xy[0], best_t2_xy[1], t2_angle)
    cell_poly = unary_union([t1.polygon, t2.polygon])
    vec_u = best_t2_xy
    
    # 2. 行内周期 - 使用缓存的结果
    step_x = find_safe_distance_optimized(cell_poly, lambda: cell_poly, (1, 0), 0.1, 2.0)
    vec_v1 = (step_x, 0)
    
    # 3. 行间堆叠 - 减少扫描点数
    floor_left = affinity.translate(cell_poly, xoff=-step_x, yoff=0)
    floor_right = affinity.translate(cell_poly, xoff=step_x, yoff=0)
    solid_floor = unary_union([floor_left, cell_poly, floor_right])
    
    min_row_height = float('inf')
    best_shear = 0
    
    # 减少扫描点数从10到6
    shear_range = np.linspace(0, step_x, 6)
    
    for shear in shear_range:
        def get_row2_template():
            return affinity.translate(cell_poly, xoff=shear, yoff=0)
        
        h = find_safe_distance_optimized(solid_floor, get_row2_template, (0, 1), 0.2, 2.0)
        
        if h < min_row_height:
            min_row_height = h
            best_shear = shear
            
    vec_v2 = (best_shear, min_row_height)
    area = step_x * min_row_height
    return area, vec_u, vec_v1, vec_v2

def compute_optimal_lattice():
    """
    计算最优晶格参数，只执行一次并缓存结果
    """
    global OPTIMAL_ANGLE_CACHE, OPTIMAL_PARAMS_CACHE
    
    if OPTIMAL_ANGLE_CACHE is not None:
        return OPTIMAL_ANGLE_CACHE, OPTIMAL_PARAMS_CACHE
    
    print("正在计算最优晶格参数...")
    start_time = time.time()
    
    min_area = float('inf')
    best_angle = 0
    best_params = None
    
    # 减小角度扫描范围，增加步长以加快计算
    angle_range = np.arange(20.0, 22.0, ANGLE_STEP * 2)  # 步长加倍
    
    for i, ang in enumerate(angle_range):
        if i % 10 == 0:
            print(f"  进度: {i}/{len(angle_range)}...")
        
        area, u, v1, v2 = optimize_lattice_strictly_fast(ang)
        
        if area < min_area:
            min_area = area
            best_angle = ang
            best_params = (u, v1, v2)
    
    OPTIMAL_ANGLE_CACHE = best_angle
    OPTIMAL_PARAMS_CACHE = best_params
    
    print(f"最优角度: {best_angle:.4f}°, 单元面积: {min_area:.6f}")
    print(f"晶格参数计算耗时: {time.time() - start_time:.2f}s")
    
    return best_angle, best_params

def generate_grid_fast(n_trees, best_angle, best_params):
    """
    快速生成网格：使用预计算的晶格参数
    """
    if best_params is None:
        return [], float('inf')
    
    u, v1, v2 = best_params
    t2_angle = best_angle + 180
    
    # 估算网格大小
    total_area = (n_trees/2) * (v1[0] * v2[1])
    est_side = math.sqrt(total_area) if total_area > 0 else 1.0
    est_cols = max(1, int(est_side / v1[0]))
    
    best_square_size = float('inf')
    best_trees = []
    
    # 只在估算值附近搜索，减少搜索范围
    col_range = range(max(1, est_cols - 3), est_cols + 4)
    
    for cols in col_range:
        rows = math.ceil((n_trees/2) / cols)
        
        # 预计算基础坐标
        temp_trees = []
        count = 0
        
        # 使用预分配的列表提高性能
        for r in range(rows):
            for c in range(cols):
                if count >= n_trees:
                    break
                
                # 坐标变换
                bx = c * v1[0] + r * v2[0]
                by = c * v1[1] + r * v2[1]
                
                # T1
                temp_trees.append({'x': bx, 'y': by, 'angle': best_angle})
                count += 1
                
                if count >= n_trees:
                    break
                
                # T2
                temp_trees.append({'x': bx + u[0], 'y': by + u[1], 'angle': t2_angle})
                count += 1
        
        # 计算包围盒
        if temp_trees:
            # 使用numpy数组加速计算
            xs = np.array([t['x'] for t in temp_trees])
            ys = np.array([t['y'] for t in temp_trees])
            
            w = xs.max() - xs.min() + 0.5
            h = ys.max() - ys.min() + 0.5
            side = max(w, h)
            
            if side < best_square_size:
                best_square_size = side
                best_trees = temp_trees
    
    # 归一化坐标
    if best_trees:
        xs = [t['x'] for t in best_trees]
        ys = [t['y'] for t in best_trees]
        min_x = min(xs)
        min_y = min(ys)
        
        for t in best_trees:
            t['x'] -= min_x
            t['y'] -= min_y
    
    return best_trees, best_square_size

def process_all_trees():
    """
    处理所有树数量：使用缓存参数加速
    """
    global OPTIMAL_ANGLE_CACHE, OPTIMAL_PARAMS_CACHE
    
    # 1. 计算最优晶格参数（只执行一次）
    best_angle, best_params = compute_optimal_lattice()
    
    if best_params is None:
        print("错误: 无法计算晶格参数")
        return []
    
    print(f"\n使用最优角度 {best_angle:.4f}° 生成所有排列...")
    
    # 2. 为每个树数量生成网格
    tree_data = []
    total_start = time.time()
    
    for n in range(1, N_TREES + 1):
        if n % 20 == 0 or n <= 5:
            print(f"  处理 {n} 棵树...")
        
        trees, size = generate_grid_fast(n, best_angle, best_params)
        
        # 收集数据
        for tree in trees:
            tree_data.append([tree['x'], tree['y'], tree['angle']])
    
    total_time = time.time() - total_start
    print(f"网格生成总耗时: {total_time:.2f}s")
    print(f"平均每棵树耗时: {total_time/N_TREES:.4f}s")
    
    return tree_data

if __name__ == "__main__":
    print("圣诞树排列优化系统 - 高性能版本")
    print(f"目标: 生成1到{N_TREES}棵圣诞树的排列")
    print("=" * 50)
    
    # 处理所有树
    all_trees_data = process_all_trees()
    
    if not all_trees_data:
        print("错误: 没有生成数据")
    else:
        print(f"\n生成数据总数: {len(all_trees_data)} 行")
        print(f"理论总数 (1+2+...+{N_TREES}): {sum(range(1, N_TREES+1))} 行")
        
        # 创建DataFrame
        if len(all_trees_data) == len(index):
            submission = pd.DataFrame(
                data=all_trees_data,
                index=index,
                columns=cols
            ).rename_axis('id')
            
            # 格式化
            for col in cols:
                submission[col] = submission[col].astype(float).round(decimals=6)
                submission[col] = 's' + submission[col].astype(str)
            
            # 保存结果
            output_file = 'submission_8295.csv'
            submission.to_csv(output_file)
            print(f"\n结果已保存到: {output_file}")
            
            # 显示前几行
            print("\n前5行数据:")
            print(submission.head())
        else:
            print(f"错误: 数据长度不匹配 ({len(all_trees_data)} != {len(index)})")
    
    print("\n" + "=" * 50)
    print("处理完成!")
    
    # 82.95