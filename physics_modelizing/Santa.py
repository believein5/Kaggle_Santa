import shapely
import pandas as pd
import os
import numpy as np


# Build the index of the submission, in the format:
#  <trees_in_problem>_<tree_index>
index = [f'{n:03d}_{t}' for n in range(1, 201) for t in range(n)]

import random
import gc
import copy
import cupy as cp
from decimal import Decimal, getcontext
from modules import *

def monitor_memory():
    """监控GPU内存使用情况"""
    try:
        mem_info = cp.cuda.runtime.memGetInfo()
        free_memory = mem_info[0] / 1024**3  # GB
        total_memory = mem_info[1] / 1024**3  # GB
        used_memory = total_memory - free_memory
        print(f"              GPU内存: {used_memory:.2f}GB / {total_memory:.2f}GB ({used_memory/total_memory*100:.1f}%)")
        return free_memory, used_memory
    except Exception as e:
        print(f"GPU内存监控失败: {e}")
        return 0, 0
    

def simulated_annealing_for_trees_gpu(num_trees, initial_trees, initial_side_length, 
                                     temp=1000, cooling_rate=0.99, iterations_per_temp=100):
    """
    使用GPU加速的模拟退火算法
    """
    current_trees = copy.deepcopy(initial_trees)
    current_side = initial_side_length
    current_energy = float(current_side ** 2)

    best_trees = copy.deepcopy(current_trees)
    best_energy = current_energy

    temperature = temp

    while temperature > 1e-8:
        for _ in range(iterations_per_temp):
            new_trees = copy.deepcopy(current_trees)
            
            tree_index = random.randint(0, num_trees - 1)
            tree = new_trees[tree_index]
            
            move_type = random.choice(['move', 'rotate'])
            if move_type == 'move':
                dx = Decimal(random.uniform(-0.1, 0.1))
                dy = Decimal(random.uniform(-0.1, 0.1))
                tree.center_x += dx
                tree.center_y += dy
            else:
                d_angle = Decimal(random.uniform(-10, 10))
                tree.angle = (tree.angle + d_angle) % 360
            
            # 更新多边形
            base_polygon = affinity.rotate(
                ChristmasTree(angle='0').polygon,
                float(tree.angle), 
                origin=(0, 0)
            )
            tree.polygon = affinity.translate(
                base_polygon,
                xoff=float(tree.center_x * scale_factor),
                yoff=float(tree.center_y * scale_factor)
            )
            
            # 检查碰撞
            all_polygons = [t.polygon for t in new_trees]
            if not check_collisions(all_polygons):
                # 使用GPU计算包围盒
                new_side = compute_side_length_gpu(new_trees)
                new_energy = float(new_side ** 2)
                
                energy_delta = new_energy - current_energy
                if energy_delta < 0 or random.random() < math.exp(-energy_delta / temperature):
                    current_trees = new_trees
                    current_energy = new_energy
                    current_side = new_side
                    
                    if current_energy < best_energy:
                        best_trees = copy.deepcopy(current_trees)
                        best_energy = current_energy
        
        temperature *= cooling_rate
    
    return best_trees, Decimal(best_energy ** 0.5) 

def compute_bounding_box_gpu(trees):
    """
    使用GPU计算所有树的联合包围盒
    """
    if not trees:
        return Decimal('0'), Decimal('0'), Decimal('0'), Decimal('0')
    
    # 提取所有多边形的顶点坐标
    all_vertices = []
    for tree in trees:
        # 获取多边形的所有顶点
        exterior_coords = list(tree.polygon.exterior.coords)
        all_vertices.extend(exterior_coords)
    
    # 转换为numpy数组
    vertices_np = np.array(all_vertices, dtype=np.float64)
    
    # 上传到GPU
    vertices_gpu = cp.asarray(vertices_np)
    
    # 在GPU上计算最小/最大值
    min_vals = cp.min(vertices_gpu, axis=0)
    max_vals = cp.max(vertices_gpu, axis=0)
    
    # 下载回CPU
    min_vals_cpu = cp.asnumpy(min_vals)
    max_vals_cpu = cp.asnumpy(max_vals)
    
    # 转换回Decimal并缩放
    minx = Decimal(str(min_vals_cpu[0])) / scale_factor
    miny = Decimal(str(min_vals_cpu[1])) / scale_factor
    maxx = Decimal(str(max_vals_cpu[0])) / scale_factor
    maxy = Decimal(str(max_vals_cpu[1])) / scale_factor
    
    return minx, miny, maxx, maxy

def compute_side_length_gpu(trees):
    """
    使用GPU计算包围盒边长
    """
    minx, miny, maxx, maxy = compute_bounding_box_gpu(trees)
    width = maxx - minx
    height = maxy - miny
    return max(width, height)

getcontext().prec = 25

# GPU加速库
print("CuPy available - GPU acceleration enabled")

pd.set_option('display.float_format', '{:.12f}'.format)

# 主循环 - 修正：这个应该放在所有函数定义之后
tree_data = []
side_lengths = []  # 存储每个n的边长
current_placed_trees = []


for n in range(80):
    num_trees = n + 1
    # 使用贪心算法生成初始解
    current_placed_trees, side = initialize_trees(num_trees, existing_trees=current_placed_trees)
    
    # # 应用模拟退火优化
    # optimized_trees, optimized_side = simulated_annealing_for_trees(
    #     num_trees, current_placed_trees, side,
    #     temp=1000, cooling_rate=0.99, iterations_per_temp=100
    # )
    # 在主循环中替换模拟退火调用
    optimized_trees, optimized_side = simulated_annealing_for_trees_gpu(
        num_trees, current_placed_trees, side,
        temp=1000, cooling_rate=0.99, iterations_per_temp=100
    )

    current_placed_trees = optimized_trees  # 更新为优化后的配置
    side_lengths.append(float(optimized_side))
    print(n+1,':' ,optimized_side)
    print(optimized_side)
    if (n+1) % 10 == 0:
        plot_results(optimized_side, current_placed_trees, n+1)
    
    for tree in current_placed_trees:
        tree_data.append([tree.center_x, tree.center_y, tree.angle])

# 计算总分 - 修正：这个应该放在主循环之后
total_score = 0.0
for n, side in enumerate(side_lengths, 1):
    side_float = float(side)
    score_component = side_float**2 / n
    total_score += score_component
    print(f"n={n}: side={side_float:.6f}, score_component={score_component:.6f}")

print(f"\n最终总分: {total_score:.6f}")

# 保存结果
cols = ['x', 'y', 'deg']
submission = pd.DataFrame(
    index=index, columns=cols, data=tree_data).rename_axis('id')

for col in cols:
    submission[col] = submission[col].astype(float).round(decimals=6)

for col in submission.columns:
    submission[col] = 's' + submission[col].astype('string')
submission.to_csv('optimized_submission.csv') 