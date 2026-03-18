import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import affinity
from decimal import Decimal, getcontext
import math

# --- 1. CONFIGURATION ---
getcontext().prec = 25
scale_factor = Decimal('1e15')

class ChristmasTree:
    """
    Represents a single tree with precise Decimal coordinates.
    """
    def __init__(self, center_x, center_y, angle_deg):
        self.cx = Decimal(str(center_x))
        self.cy = Decimal(str(center_y))
        self.angle = float(angle_deg)

        # Dimensions
        trunk_w = Decimal('0.15'); trunk_h = Decimal('0.2')
        base_w = Decimal('0.7');   base_y = Decimal('0.0')
        mid_w = Decimal('0.4');    tier_2_y = Decimal('0.25')
        top_w = Decimal('0.25');   tier_1_y = Decimal('0.5')
        tip_y = Decimal('0.8');    trunk_bottom_y = -trunk_h

        # Base Coordinates (Unit Scale)
        coords = [
            (Decimal('0.0'), tip_y),
            (top_w/2, tier_1_y), (top_w/4, tier_1_y),
            (mid_w/2, tier_2_y), (mid_w/4, tier_2_y),
            (base_w/2, base_y), (trunk_w/2, base_y), (trunk_w/2, trunk_bottom_y),
            (-trunk_w/2, trunk_bottom_y), (-trunk_w/2, base_y), (-base_w/2, base_y),
            (-mid_w/4, tier_2_y), (-mid_w/2, tier_2_y),
            (-top_w/4, tier_1_y), (-top_w/2, tier_1_y)
        ]
        
        # Scale immediately
        scaled = [(x * scale_factor, y * scale_factor) for x, y in coords]
        
        # Create Polygon (Float for Shapely physics, but we track Decimal position)
        poly = Polygon([(float(x), float(y)) for x, y in scaled])
        
        # Apply Local Rotation (Individual tree orientation)
        poly = affinity.rotate(poly, self.angle, origin=(0, 0))
        
        # Translate to position
        self.polygon = affinity.translate(poly, xoff=float(self.cx), yoff=float(self.cy))

    def get_rotated_decimal_coords(self, global_rotation_deg):
        """
        Manually rotates the Decimal coordinates to preserve precision 
        during the final global rotation visualization.
        """
        # Convert angle to radians
        rad = Decimal(math.radians(global_rotation_deg))
        cos_a = Decimal(math.cos(rad))
        sin_a = Decimal(math.sin(rad))
        
        # Reconstruct the polygon points from the instance's current shapely polygon
        # Note: This takes the already locally rotated/translated points
        raw_x, raw_y = self.polygon.exterior.xy
        
        new_coords = []
        for x_flt, y_flt in zip(raw_x, raw_y):
            # Convert float back to Decimal for the rotation calculation
            x = Decimal(x_flt)
            y = Decimal(y_flt)
            
            # Global Rotation formula
            rx = x * cos_a - y * sin_a
            ry = x * sin_a + y * cos_a
            new_coords.append((rx, ry))
            
        return new_coords

def find_tightest_spacings():
    """
    Binary search for optimal dx, dy (Physics Simulation).
    """
    print("Calculating optimal atomic spacing...")
    zipper_y_offset = Decimal('0.8') * scale_factor
    
    # 1. Horizontal (dx)
    t_up = ChristmasTree(0, 0, 0)
    low, high = Decimal('0.0'), Decimal('0.7') * scale_factor
    best_dx = high
    
    for _ in range(30):
        mid = (low + high) / 2
        t_down = ChristmasTree(mid, zipper_y_offset, 180)
        if t_up.polygon.intersects(t_down.polygon):
            low = mid
        else:
            best_dx = mid
            high = mid
    final_dx = best_dx + (Decimal('0.001') * scale_factor) # Safety buffer

    # 2. Vertical (dy)
    s1_up = ChristmasTree(0, 0, 0)
    s1_down = ChristmasTree(final_dx, zipper_y_offset, 180)
    strip1 = unary_union([s1_up.polygon, s1_down.polygon])
    
    low, high = Decimal('0.5') * scale_factor, Decimal('1.5') * scale_factor
    best_dy = high
    
    for _ in range(30):
        mid = (low + high) / 2
        strip2 = affinity.translate(strip1, xoff=0, yoff=float(mid))
        if strip1.intersects(strip2):
            low = mid
        else:
            best_dy = mid
            high = mid
    final_dy = best_dy + (Decimal('0.001') * scale_factor)
    
    return final_dx, final_dy

def solve_rotated_parcel(n_trees):
    dx, dy = find_tightest_spacings()
    zipper_y_offset = Decimal('0.8') * scale_factor
    
    best_side = Decimal('Infinity')
    best_config = {} # Stores (rows, cols, rotation_angle, trees)
    
    # Check every grid shape
    max_cols = int(n_trees) + 1
    
    for cols in range(1, max_cols):
        rows = math.ceil(n_trees / cols)
        
        # Theoretical Dimensions of this block
        # Width ~ cols * dx + tree_width
        # Height ~ rows * dy + tree_height
        # We calculate precise bounds by generating the corners or full trees.
        # For speed, we'll generate trees (N=200 is fast enough).
        
        current_trees = []
        for r in range(rows):
            for c in range(cols):
                if len(current_trees) >= n_trees: break
                
                cx = c * dx
                cy = r * dy
                angle = 0 if c % 2 == 0 else 180
                cy_offset = 0 if c % 2 == 0 else zipper_y_offset
                
                current_trees.append(ChristmasTree(cx, cy + cy_offset, angle))
        
        if not current_trees: continue

        # Get Axis-Aligned Bounds
        all_bounds = [t.polygon.bounds for t in current_trees]
        min_x = min(b[0] for b in all_bounds)
        min_y = min(b[1] for b in all_bounds)
        max_x = max(b[2] for b in all_bounds)
        max_y = max(b[3] for b in all_bounds)
        
        w = Decimal(max_x) - Decimal(min_x)
        h = Decimal(max_y) - Decimal(min_y)
        
        # Strategy A: 0 Degree (Standard)
        side_0 = max(w, h)
        
        # Strategy B: 45 Degree Rotation
        # The bounding box side of a rectangle (w, h) rotated by 45 deg 
        # is (w + h) / sqrt(2).
        # This works perfectly if the hull is roughly rectangular.
        sqrt_2 = Decimal(math.sqrt(2))
        side_45 = (w + h) / sqrt_2
        
        # Pick the winner for this specific grid shape
        if side_0 < side_45:
            current_best = side_0
            angle = 0
        else:
            current_best = side_45
            angle = 45

        if current_best < best_side:
            best_side = current_best
            best_config = {
                'trees': current_trees,
                'angle': angle,
                'raw_w': w,
                'raw_h': h
            }
            
    return best_side, best_config

def plot_final_solution(side, config, n_trees):
    trees = config['trees']
    angle = config['angle']
    
    print(f"Plotting... Best Configuration: Angle {angle}°")
    
    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = plt.cm.get_cmap('coolwarm')
    
    all_x = []
    all_y = []
    
    # Plotting loop
    # We manually rotate the coordinates for the plot to match the calculated dimension
    for i, t in enumerate(trees):
        # Get coordinates rotated by the global optimization angle (0 or 45)
        coords = t.get_rotated_decimal_coords(angle)
        
        # Unzip
        xs = [float(pt[0]) for pt in coords]
        ys = [float(pt[1]) for pt in coords]
        
        all_x.extend(xs)
        all_y.extend(ys)
        
        ax.fill(xs, ys, color=cmap(i/n_trees), alpha=0.8)
        ax.plot(xs, ys, color='black', linewidth=0.2)

    # Calculate bounds of the rotated cloud
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    
    # Center point
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    
    # Draw the Parcel Square
    rect_side = float(side)
    
    square = Rectangle(
        (cx - rect_side/2, cy - rect_side/2),
        rect_side, rect_side,
        fill=False, edgecolor='red', linewidth=3, linestyle='--',
        label='Optimized Parcel'
    )
    ax.add_patch(square)
    
    margin = rect_side * 0.1
    ax.set_xlim(cx - rect_side/2 - margin, cx + rect_side/2 + margin)
    ax.set_ylim(cy - rect_side/2 - margin, cy + rect_side/2 + margin)
    ax.set_aspect('equal')
    ax.axis('off')

    plt.title(f"Global Rotation Optimized ({n_trees} Trees)\nScale: 1e15 | Min Side: {side:.6E}\nGlobal Tilt: {angle}°", fontsize=14)
    plt.legend(loc='upper right')
    plt.show()

if __name__ == "__main__":
    N = 10
    print(f"Optimizing for {N} trees with Global Rotation allowed...")
    
    min_side, config = solve_rotated_parcel(N)
    
    print("="*50)
    print(f"OPTIMIZATION RESULT")
    print(f"Trees: {N}")
    print(f"Grid Size: {config['raw_w']:.2E} x {config['raw_h']:.2E} (before rotation)")
    print(f"Optimal Rotation: {config['angle']} degrees")
    print(f"Final Square Side: {min_side:.10E}")
    print("="*50)
    
    plot_final_solution(min_side, config, N)