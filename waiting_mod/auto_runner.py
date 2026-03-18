import subprocess
import shutil
import os
import sys
import time
import random
import math
import json
import numpy as np
import pandas as pd
from datetime import datetime

# --- 配置 ---
CPP_SOURCE = "single_group_optimizer.cpp"
EXEC_NAME = "single_group_optimizer"
if os.name == 'nt': EXEC_NAME += ".exe"

CURRENT_FILE = "../submission_merged_best.csv" # 请确认路径正确
TEMP_FILE = "submission_temp.csv"
STATE_FILE = "miner_state.json" 

# 基础几何
BASE_POINTS = np.array([
    (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25),
    (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0),
    (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
])

class StateManager:
    def __init__(self, filepath):
        self.filepath = filepath
        self.data = {}
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r') as f:
                    self.data = json.load(f)
            except:
                self.data = {}
    
    def save(self):
        with open(self.filepath, 'w') as f:
            json.dump(self.data, f, indent=2)

    def get_stats(self, n):
        sn = str(n)
        if sn not in self.data:
            self.data[sn] = {"fails": 0, "attempts": 0, "last_imp_time": 0}
        return self.data[sn]

    def record_attempt(self, n, success):
        sn = str(n)
        stats = self.get_stats(n)
        stats["attempts"] += 1
        
        if success:
            stats["fails"] = 0
            stats["last_imp_time"] = time.time()
        else:
            stats["fails"] += 1
            
        self.save()

def compile_cpp():
    if not os.path.exists(EXEC_NAME):
        print("正在编译 C++ ...")
        cmd = ["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-o", EXEC_NAME, CPP_SOURCE]
        try:
            subprocess.check_call(cmd)
        except:
            print("编译失败，请检查环境。")
            sys.exit(1)

def calculate_exact_score(group_df):
    n = group_df['N'].iloc[0]
    xs = group_df['x'].values
    ys = group_df['y'].values
    degs = group_df['deg'].values
    rads = np.radians(degs)
    cos_a, sin_a = np.cos(rads), np.sin(rads)
    
    min_x, max_x = 1e9, -1e9
    min_y, max_y = 1e9, -1e9
    
    for i in range(len(xs)):
        R = np.array([[cos_a[i], -sin_a[i]], [sin_a[i], cos_a[i]]])
        trans_pts = BASE_POINTS.dot(R.T) + np.array([xs[i], ys[i]])
        min_x = min(min_x, trans_pts[:,0].min())
        max_x = max(max_x, trans_pts[:,0].max())
        min_y = min(min_y, trans_pts[:,1].min())
        max_y = max(max_y, trans_pts[:,1].max())
        
    side = max(max_x - min_x, max_y - min_y)
    return side, (side ** 2) / n

def get_smart_params(n, fails):
    base_iters = 20000
    base_restarts = 64
    
    if n <= 10: 
        base_iters *= 3
        base_restarts *= 4
    elif n <= 50:
        base_iters *= 2
        base_restarts *= 2
        
    multiplier = 1.0 + (fails * 0.2) 
    iters = int(base_iters * multiplier)
    restarts = int(base_restarts * multiplier)
    
    iters = min(iters, 300000)
    restarts = min(restarts, 1024)
    
    return iters, restarts

def main():
    compile_cpp()
    state_manager = StateManager(STATE_FILE)
    
    print(f"activate")
    print(f"state: {STATE_FILE}")
    print("-" * 50)
    
    while True:
        try:
            df = pd.read_csv(CURRENT_FILE)
        except Exception as e:
            print(f"\n读取文件失败，重试中... {e}")
            time.sleep(2)
            continue

        for col in ['x', 'y', 'deg']:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.replace('s', '', regex=False).astype(float)
        df['N'] = df['id'].apply(lambda x: int(x.split('_')[0]))

        candidates = []
        total_score_sum = 0
        
        for n, group in df.groupby('N'):
            side, score_contrib = calculate_exact_score(group)
            total_score_sum += score_contrib
            
            stats = state_manager.get_stats(n)
            fails = stats["fails"]
            
            priority = score_contrib 
            decay = 0.8 ** fails
            
            time_diff = time.time() - stats["last_imp_time"]
            if time_diff > 3600 and fails > 5:
                decay += 0.2 
                
            final_weight = priority * decay
            
            candidates.append({
                'n': n, 'fails': fails, 'weight': final_weight
            })

        candidates.sort(key=lambda x: x['weight'], reverse=True)
        pool = candidates[:30]
        weights = [c['weight'] for c in pool]
        total_w = sum(weights)
        probs = [w / total_w for w in weights]
        target = np.random.choice(pool, p=probs)
        n = target['n']
        fails = target['fails']
        
        iters, restarts = get_smart_params(n, fails)
        
        # === 动态状态栏 (覆盖同一行) ===
        status_msg = f"\r[总分: {total_score_sum:.4f}]   正在挖掘 N={n:<3} (连败:{fails}) | Iters={iters}..."
        sys.stdout.write(status_msg)
        sys.stdout.flush()
        
        env = os.environ.copy()
        env['GROUP_NUMBER'] = str(n)
        env['OMP_NUM_THREADS'] = str(os.cpu_count())

        cmd = [os.path.abspath(EXEC_NAME), "-i", CURRENT_FILE, "-o", TEMP_FILE, 
               "-n", str(iters), "-r", str(restarts)]

        try:
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True)
            success = False
            output_buffer = []

            for line in p.stdout:
                if "Improvement" in line or "FIXED" in line:
                    output_buffer.append(line.strip())
                    success = True
            p.wait()
            
            state_manager.record_attempt(n, success)
            
            if success and os.path.exists(TEMP_FILE):
                # 只有成功时才换行并打印详情
                sys.stdout.write("\n") # 换行，保留上一行的状态作为历史记录
                for line in output_buffer:
                    print(f"✨ {line}")
                
                # 再次读取临时文件确认分数 (可选，双重保险)
                shutil.move(TEMP_FILE, CURRENT_FILE)
                print(f"✅ N={n} 更新成功！[{datetime.now().strftime('%H:%M:%S')}]")
                print("-" * 50) # 分隔线
            else:
                if os.path.exists(TEMP_FILE): os.remove(TEMP_FILE)
                # 失败时不输出任何新行，直接覆盖当前状态栏
                
        except Exception as e:
            sys.stdout.write(f"\n❌ Error: {e}\n")
            
        time.sleep(0.05)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止。")