import pymunk
from shapely.geometry import Polygon
from modules import *

def create_tree_body(space, center_x=0.0, center_y=0.0, angle_degrees=0.0):
    """
    根据精确的圣诞树多边形，创建一个物理刚体和碰撞形状。
    
    参数:
        space: pymunk物理空间
        center_x, center_y: 树的初始位置
        angle_degrees: 树的初始旋转角度（度）
    
    返回:
        body: 树的物理刚体
        shape: 树的碰撞形状
    """
    # 1. 使用现有类生成精确的多边形
    # 注意：ChristmasTree内部使用了高精度Decimal和scale_factor，我们需要将其转换回物理引擎使用的浮点数。
    tree_obj = ChristmasTree(
        center_x=str(center_x), 
        center_y=str(center_y), 
        angle=str(angle_degrees)
    )
    
    # 2. 获取多边形顶点并转换为物理坐标
    # tree_obj.polygon 是经过缩放(shapely.geometry.Polygon)对象，需要提取其顶点并解除缩放。
    polygon_exterior = tree_obj.polygon.exterior
    
    # 获取顶点坐标 (此时是放大的整数坐标)
    scaled_coords = list(polygon_exterior.coords)
    
    # 转换为物理世界坐标 (除以 scale_factor)
    physical_vertices = []
    for x_scaled, y_scaled in scaled_coords:
        x = float(Decimal(x_scaled) / scale_factor)
        y = float(Decimal(y_scaled) / scale_factor)
        physical_vertices.append((x, y))
    
    # 注意：shapely多边形首尾顶点相同，pymunk不需要，所以去掉最后一个重复点
    if physical_vertices[0] == physical_vertices[-1]:
        physical_vertices = physical_vertices[:-1]
    
    # 3. 创建物理刚体
    # 计算多边形的质心（作为刚体定位点），这里简化为顶点平均值
    cx = sum(v[0] for v in physical_vertices) / len(physical_vertices)
    cy = sum(v[1] for v in physical_vertices) / len(physical_vertices)
    
    # 创建刚体：1个单位质量，转动惯量根据多边形计算
    body = pymunk.Body(mass=1, moment=pymunk.moment_for_poly(1, physical_vertices))
    body.position = pymunk.Vec2d(cx, cy) # 将刚体位置设为其几何中心
    
    # 4. 调整顶点坐标：让顶点坐标相对于刚体自身（局部坐标系）
    # 即，每个顶点坐标减去质心，使得多边形“围绕”其质心定义。
    local_vertices = [(v[0] - cx, v[1] - cy) for v in physical_vertices]
    
    # 5. 创建精确的碰撞形状
    shape = pymunk.Poly(body, local_vertices)
    shape.elasticity = 0.2  # 弹性：值越小，碰撞后“弹起”越小，越易稳定
    shape.friction = 0.6    # 摩擦：防止树之间过度滑动
    
    # 6. 设置刚体的初始状态（旋转和位置）
    # 注意：树的初始角度已在ChristmasTree生成多边形时通过旋转处理，所以刚体角度设为0。
    # 但如果我们想在物理世界中动态旋转它，可以在这里设置：
    # body.angle = math.radians(angle_degrees) 
    # 然而，更一致的做法是：将“角度”作为树的固有属性，通过ChristmasTree生成对应旋转后的多边形。
    # 本例中，我们已在第一步通过ChristmasTree(angle=...)完成了旋转，所以刚体角度保持0即可。
    
    # 7. 将刚体和形状添加到物理空间
    space.add(body, shape)
    
    return body, shape

# 使用示例
def setup_forest(space, num_trees, initial_radius=10.0):
    """在物理空间中设置一片精确的圣诞树林"""
    bodies = []
    shapes = []
    
    for i in range(num_trees):
        # 将树均匀放置在一个初始圆圈上，避免起始时大量重叠
        angle = 2 * math.pi * i / num_trees
        x = initial_radius * math.cos(angle)
        y = initial_radius * math.sin(angle)
        # 树也可以有一些随机朝向
        tree_angle = random.uniform(0, 360)
        
        body, shape = create_tree_body(space, x, y, tree_angle)
        bodies.append(body)
        shapes.append(shape)
        print(f"创建树 {i+1}: 位置({x:.2f}, {y:.2f}), 朝向{tree_angle:.1f}度")
    
    return bodies, shapes

setup_forest([10,10], 10, initial_radius=10.0)