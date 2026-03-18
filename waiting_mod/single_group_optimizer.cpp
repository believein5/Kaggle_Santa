/*
 * Single Group Optimizer for Christmas Tree Packing
 * 
 * Features:
 * - Simulated Annealing with multiple mutation strategies
 * - OpenMP Parallelism for multi-start optimization
 * - Fast geometric intersection (AABB pruning + Point-in-Poly + Segment Intersection)
 * - Xoroshiro128+ Fast RNG
 * 
 * Compile: g++ -O3 -march=native -std=c++17 -fopenmp -o single_group_optimizer single_group_optimizer.cpp
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <map>
#include <string>
#include <random>
#include <chrono>
#include <tuple>
#include <cstring>
#include <omp.h>

using namespace std;

// --- Configuration ---
constexpr int MAX_N = 200;       // Max trees supported
constexpr int NV = 15;           // Number of vertices per tree
constexpr long double PI = 3.14159265358979323846L;

// Tree Polygon Definition (Relative to center)
alignas(64) const long double TX[NV] = {0,0.125,0.0625,0.2,0.1,0.35,0.075,0.075,-0.075,-0.075,-0.35,-0.1,-0.2,-0.0625,-0.125};
alignas(64) const long double TY[NV] = {0.8,0.5,0.5,0.25,0.25,0,0,-0.2,-0.2,0,0,0.25,0.25,0.5,0.5};

// --- Fast Random Number Generator (Xoroshiro128+) ---
struct FastRNG {
    uint64_t s[2];

    FastRNG(uint64_t seed = 42) {
        // Seeding using splitmix64 logic to ensure good distribution
        uint64_t z = (seed + 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[0] = z ^ (z >> 31);
        
        z = (s[0] + 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[1] = z ^ (z >> 31);
    }

    inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next() {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = s0 + s1;
        s1 ^= s0;
        s[0] = rotl(s0, 24) ^ s1 ^ (s1 << 16); // a, b
        s[1] = rotl(s1, 37); // c
        return result;
    }

    // Random float [0, 1)
    inline long double rf() {
        return (next() >> 11) * 0x1.0p-53L;
    }

    // Random float [-1, 1)
    inline long double rf2() {
        return rf() * 2.0L - 1.0L;
    }

    // Random integer [0, n-1]
    inline int ri(int n) {
        return next() % n;
    }

    // Box-Muller transform for Gaussian distribution
    inline long double gaussian() {
        long double u1 = rf();
        long double u2 = rf();
        if(u1 < 1e-100L) u1 = 1e-100L;
        return sqrtl(-2.0L * logl(u1)) * cosl(2.0L * PI * u2);
    }
};

// --- Geometry Structures ---
struct Poly {
    long double px[NV], py[NV]; // Transformed vertices
    long double x0, y0, x1, y1; // AABB (Axis Aligned Bounding Box)
};

// Transform local tree definition to global coordinates
inline void getPoly(long double cx, long double cy, long double deg, Poly& q) {
    long double rad = deg * (PI / 180.0L);
    long double s = sinl(rad);
    long double c = cosl(rad);
    
    long double minx = 1e18L, miny = 1e18L;
    long double maxx = -1e18L, maxy = -1e18L;

    for (int i = 0; i < NV; i++) {
        // Rotation + Translation
        long double x = TX[i] * c - TY[i] * s + cx;
        long double y = TX[i] * s + TY[i] * c + cy;
        
        q.px[i] = x; 
        q.py[i] = y;
        
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
    }
    q.x0 = minx; q.y0 = miny;
    q.x1 = maxx; q.y1 = maxy;
}

// Point in Polygon test (Ray casting)
inline bool pip(long double px, long double py, const Poly& q) {
    bool inside = false;
    int j = NV - 1;
    for (int i = 0; i < NV; i++) {
        if (((q.py[i] > py) != (q.py[j] > py)) &&
            (px < (q.px[j] - q.px[i]) * (py - q.py[i]) / (q.py[j] - q.py[i]) + q.px[i])) {
            inside = !inside;
        }
        j = i;
    }
    return inside;
}

// Line Segment Intersection
inline bool segInt(long double ax, long double ay, long double bx, long double by,
                   long double cx, long double cy, long double dx, long double dy) {
    auto ccw = [](long double p1x, long double p1y, long double p2x, long double p2y, long double p3x, long double p3y) {
        return (p2x - p1x) * (p3y - p1y) - (p2y - p1y) * (p3x - p1x);
    };
    
    long double d1 = ccw(cx, cy, dx, dy, ax, ay);
    long double d2 = ccw(cx, cy, dx, dy, bx, by);
    long double d3 = ccw(ax, ay, bx, by, cx, cy);
    long double d4 = ccw(ax, ay, bx, by, dx, dy);

    // Simplified check: pure crossing
    return ((d1 > 1e-9L) != (d2 > 1e-9L)) && ((d3 > 1e-9L) != (d4 > 1e-9L));
}

// Full Overlap Check
inline bool overlap(const Poly& a, const Poly& b) {
    // 1. AABB Pruning (Fastest)
    if (a.x1 < b.x0 || b.x1 < a.x0 || a.y1 < b.y0 || b.y1 < a.y0) return false;

    // 2. Vertex inside Polygon (Check if any point of A is in B, or B in A)
    for (int i = 0; i < NV; i++) {
        if (pip(a.px[i], a.py[i], b)) return true;
        if (pip(b.px[i], b.py[i], a)) return true;
    }

    // 3. Edge Intersection (Check if any edges cross)
    for (int i = 0; i < NV; i++) {
        int ni = (i + 1) % NV;
        for (int j = 0; j < NV; j++) {
            int nj = (j + 1) % NV;
            if (segInt(a.px[i], a.py[i], a.px[ni], a.py[ni],
                      b.px[j], b.py[j], b.px[nj], b.py[nj])) return true;
        }
    }
    return false;
}

// --- Configuration State ---
struct Cfg {
    int n;
    long double x[MAX_N];
    long double y[MAX_N];
    long double a[MAX_N];
    Poly pl[MAX_N]; // Cache transformed polygons
    
    // Global bounding box
    long double gx0, gy0, gx1, gy1;

    inline void upd(int i) { 
        getPoly(x[i], y[i], a[i], pl[i]); 
    }

    inline void updAll() {
        for (int i = 0; i < n; i++) upd(i);
        updGlobal();
    }

    inline void updGlobal() {
        gx0 = 1e18L; gy0 = 1e18L;
        gx1 = -1e18L; gy1 = -1e18L;
        for (int i = 0; i < n; i++) {
            if (pl[i].x0 < gx0) gx0 = pl[i].x0;
            if (pl[i].x1 > gx1) gx1 = pl[i].x1;
            if (pl[i].y0 < gy0) gy0 = pl[i].y0;
            if (pl[i].y1 > gy1) gy1 = pl[i].y1;
        }
    }

    inline bool hasOvl(int i) const {
        for (int j = 0; j < n; j++) {
            if (i != j && overlap(pl[i], pl[j])) return true;
        }
        return false;
    }

    inline bool anyOvl() const {
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (overlap(pl[i], pl[j])) return true;
            }
        }
        return false;
    }

    inline long double width() const { return gx1 - gx0; }
    inline long double height() const { return gy1 - gy0; }
    inline long double side() const { return max(width(), height()); }
    inline long double score() const { long double s = side(); return s * s / n; }

    // Get trees on the boundary (candidates for movement)
    void getBoundary(vector<int>& b) const {
        b.clear();
        long double eps = 0.01L; // Trees within 0.01 of the edge
        for (int i = 0; i < n; i++) {
            if (pl[i].x0 - gx0 < eps || gx1 - pl[i].x1 < eps ||
                pl[i].y0 - gy0 < eps || gy1 - pl[i].y1 < eps) {
                b.push_back(i);
            }
        }
    }
};

// --- Optimization Operators ---

// Squeeze: Linear compression towards center
Cfg squeeze(Cfg c) {
    long double cx = (c.gx0 + c.gx1) / 2.0L;
    long double cy = (c.gy0 + c.gy1) / 2.0L;
    
    // Attempt aggressive scale down
    for (long double scale = 0.9995L; scale >= 0.95L; scale -= 0.0005L) {
        Cfg trial = c;
        for (int i = 0; i < c.n; i++) {
            trial.x[i] = cx + (c.x[i] - cx) * scale;
            trial.y[i] = cy + (c.y[i] - cy) * scale;
        }
        trial.updAll();
        
        if (!trial.anyOvl()) {
            c = trial; // Success, keep this smaller state and try squeezing more
        } else {
            break; // Stop if overlap occurs
        }
    }
    return c;
}

// Compaction: Try moving trees towards center individually
Cfg compaction(Cfg c, int iters) {
    long double bs = c.side();
    
    for (int it = 0; it < iters; it++) {
        long double cx = (c.gx0 + c.gx1) / 2.0L;
        long double cy = (c.gy0 + c.gy1) / 2.0L;
        bool improved = false;
        
        for (int i = 0; i < c.n; i++) {
            long double ox = c.x[i], oy = c.y[i];
            long double dx = cx - c.x[i], dy = cy - c.y[i];
            long double d = sqrtl(dx*dx + dy*dy);
            
            if (d < 1e-6L) continue;
            
            // Try small steps towards center
            for (long double step : {0.02L, 0.008L, 0.003L, 0.001L, 0.0004L}) {
                c.x[i] = ox + dx/d * step;
                c.y[i] = oy + dy/d * step;
                c.upd(i);
                
                if (!c.hasOvl(i)) {
                    c.updGlobal();
                    if (c.side() < bs - 1e-12L) {
                        bs = c.side();
                        improved = true;
                        ox = c.x[i]; oy = c.y[i]; // Commit
                    } else {
                        // Revert if box didn't shrink, or keep? 
                        // Strategy: Only keep if valid. But to shrink box, boundary items must move.
                        // For now revert to keep tight packing without overlap.
                        c.x[i] = ox; c.y[i] = oy; c.upd(i);
                    }
                } else {
                    c.x[i] = ox; c.y[i] = oy; c.upd(i); // Revert overlap
                }
            }
        }
        c.updGlobal();
        if (!improved) break;
    }
    return c;
}

// Local Search: Deterministic small moves
Cfg localSearch(Cfg c, int maxIter) {
    long double bs = c.side();
    // Move steps
    const long double steps[] = {0.01L, 0.004L, 0.0015L, 0.0006L, 0.00025L, 0.0001L};
    // Rotation steps
    const long double rots[] = {5.0L, 2.0L, 0.8L, 0.3L, 0.1L};
    
    const int dx[] = {1,-1,0,0,1,1,-1,-1};
    const int dy[] = {0,0,1,-1,1,-1,1,-1};

    for (int iter = 0; iter < maxIter; iter++) {
        bool improved = false;
        
        for (int i = 0; i < c.n; i++) {
            // Strategy 1: Move towards center
            long double cx = (c.gx0 + c.gx1) / 2.0L;
            long double cy = (c.gy0 + c.gy1) / 2.0L;
            long double ddx = cx - c.x[i];
            long double ddy = cy - c.y[i];
            long double dist = sqrtl(ddx*ddx + ddy*ddy);
            
            if (dist > 1e-6L) {
                for (long double st : steps) {
                    long double ox = c.x[i], oy = c.y[i];
                    c.x[i] += ddx/dist * st;
                    c.y[i] += ddy/dist * st;
                    c.upd(i);
                    if (!c.hasOvl(i)) {
                         c.updGlobal();
                         if (c.side() < bs - 1e-12L) { bs = c.side(); improved = true; }
                         else { c.x[i]=ox; c.y[i]=oy; c.upd(i); c.updGlobal(); }
                    } else {
                        c.x[i]=ox; c.y[i]=oy; c.upd(i);
                    }
                }
            }

            // Strategy 2: Random directions 
            // (Implemented as iterating 8 directions)
            for (long double st : steps) {
                for (int d = 0; d < 8; d++) {
                    long double ox=c.x[i], oy=c.y[i];
                    c.x[i] += dx[d]*st;
                    c.y[i] += dy[d]*st;
                    c.upd(i);
                    if (!c.hasOvl(i)) {
                         c.updGlobal();
                         if (c.side() < bs - 1e-12L) { bs = c.side(); improved = true; }
                         else { c.x[i]=ox; c.y[i]=oy; c.upd(i); c.updGlobal(); }
                    } else {
                        c.x[i]=ox; c.y[i]=oy; c.upd(i);
                    }
                }
            }

            // Strategy 3: Rotation
            for (long double rt : rots) {
                for (long double da : {rt, -rt}) {
                    long double oa = c.a[i];
                    c.a[i] += da;
                    // Normalize angle
                    while (c.a[i] < 0) c.a[i] += 360.0L;
                    while (c.a[i] >= 360.0L) c.a[i] -= 360.0L;
                    c.upd(i);
                    if (!c.hasOvl(i)) {
                         c.updGlobal();
                         if (c.side() < bs - 1e-12L) { bs = c.side(); improved = true; }
                         else { c.a[i]=oa; c.upd(i); c.updGlobal(); }
                    } else {
                        c.a[i]=oa; c.upd(i);
                    }
                }
            }
        }
        if (!improved) break;
    }
    return c;
}

bool swapTrees(Cfg& c, int i, int j) {
    if (i == j || i >= c.n || j >= c.n) return false;
    swap(c.x[i], c.x[j]);
    swap(c.y[i], c.y[j]);
    swap(c.a[i], c.a[j]);
    c.upd(i);
    c.upd(j);
    // Only accept swap if valid
    return !c.hasOvl(i) && !c.hasOvl(j);
}

// Simulated Annealing
Cfg sa_opt(Cfg c, int iter, long double T0, long double Tm, uint64_t seed) {
    FastRNG rng(seed);
    Cfg best = c;
    Cfg cur = c;
    
    long double bs = best.side();
    long double cs = bs;
    
    long double T = T0;
    long double alpha = powl(Tm / T0, 1.0L / iter);
    int noImp = 0;

    for (int it = 0; it < iter; it++) {
        // --- Mutation Strategies ---
        int mt = rng.ri(11); // 0..10
        long double sc = T / T0; // Scale factor based on temp
        bool valid = true;
        
        // 0. Gaussian Move
        if (mt == 0) {
            int i = rng.ri(c.n);
            long double ox=cur.x[i], oy=cur.y[i];
            cur.x[i] += rng.gaussian() * 0.5L * sc;
            cur.y[i] += rng.gaussian() * 0.5L * sc;
            cur.upd(i);
            if (cur.hasOvl(i)) { cur.x[i]=ox; cur.y[i]=oy; cur.upd(i); valid=false; }
        }
        // 1. Centripetal Move (biased towards center)
        else if (mt == 1) {
            int i = rng.ri(c.n);
            long double ox=cur.x[i], oy=cur.y[i];
            long double bcx = (cur.gx0+cur.gx1)/2.0L;
            long double bcy = (cur.gy0+cur.gy1)/2.0L;
            long double dx = bcx - cur.x[i], dy = bcy - cur.y[i];
            long double d = sqrtl(dx*dx + dy*dy);
            if (d > 1e-6L) {
                cur.x[i] += dx/d * rng.rf() * 0.6L * sc;
                cur.y[i] += dy/d * rng.rf() * 0.6L * sc;
            }
            cur.upd(i);
            if (cur.hasOvl(i)) { cur.x[i]=ox; cur.y[i]=oy; cur.upd(i); valid=false; }
        }
        // 2. Large Rotation
        else if (mt == 2) {
            int i = rng.ri(c.n);
            long double oa = cur.a[i];
            cur.a[i] += rng.gaussian() * 80.0L * sc;
            while(cur.a[i]<0) cur.a[i]+=360.0L; while(cur.a[i]>=360.0L) cur.a[i]-=360.0L;
            cur.upd(i);
            if (cur.hasOvl(i)) { cur.a[i]=oa; cur.upd(i); valid=false; }
        }
        // 3. Combined Move+Rotate
        else if (mt == 3) {
            int i = rng.ri(c.n);
            long double ox=cur.x[i], oy=cur.y[i], oa=cur.a[i];
            cur.x[i] += rng.rf2() * 0.5L * sc;
            cur.y[i] += rng.rf2() * 0.5L * sc;
            cur.a[i] += rng.rf2() * 60.0L * sc;
            while(cur.a[i]<0) cur.a[i]+=360.0L; while(cur.a[i]>=360.0L) cur.a[i]-=360.0L;
            cur.upd(i);
            if (cur.hasOvl(i)) { cur.x[i]=ox; cur.y[i]=oy; cur.a[i]=oa; cur.upd(i); valid=false; }
        }
        // 4. Boundary Push (Pick tree on boundary, push in)
        else if (mt == 4) {
            vector<int> boundary; cur.getBoundary(boundary);
            if (!boundary.empty()) {
                int i = boundary[rng.ri(boundary.size())];
                long double ox=cur.x[i], oy=cur.y[i], oa=cur.a[i];
                long double bcx = (cur.gx0+cur.gx1)/2.0L, bcy = (cur.gy0+cur.gy1)/2.0L;
                long double dx = bcx - cur.x[i], dy = bcy - cur.y[i];
                long double d = sqrtl(dx*dx + dy*dy);
                if (d > 1e-6L) {
                    cur.x[i] += dx/d * rng.rf() * 0.7L * sc;
                    cur.y[i] += dy/d * rng.rf() * 0.7L * sc;
                }
                cur.a[i] += rng.rf2() * 50.0L * sc;
                while(cur.a[i]<0) cur.a[i]+=360.0L; while(cur.a[i]>=360.0L) cur.a[i]-=360.0L;
                cur.upd(i);
                if (cur.hasOvl(i)) { cur.x[i]=ox; cur.y[i]=oy; cur.a[i]=oa; cur.upd(i); valid=false; }
            } else valid = false;
        }
        // 5. Global Contract (Small squeeze)
        else if (mt == 5) {
            long double factor = 1.0L - rng.rf() * 0.004L * sc;
            long double cx = (cur.gx0 + cur.gx1) / 2.0L;
            long double cy = (cur.gy0 + cur.gy1) / 2.0L;
            Cfg trial = cur;
            for(int i=0; i<c.n; i++) {
                trial.x[i] = cx + (cur.x[i] - cx) * factor;
                trial.y[i] = cy + (cur.y[i] - cy) * factor;
            }
            trial.updAll();
            if (!trial.anyOvl()) cur = trial;
            else valid = false;
        }
        // 6. Levy Flight (Jump)
        else if (mt == 6) {
            int i = rng.ri(c.n);
            long double ox=cur.x[i], oy=cur.y[i];
            long double levy = powl(rng.rf() + 0.001L, -1.3L) * 0.008L;
            cur.x[i] += rng.rf2() * levy;
            cur.y[i] += rng.rf2() * levy;
            cur.upd(i);
            if (cur.hasOvl(i)) { cur.x[i]=ox; cur.y[i]=oy; cur.upd(i); valid=false; }
        }
        // 7. Pair Move (Move 2 trees together)
        else if (mt == 7 && c.n > 1) {
            int i = rng.ri(c.n);
            int j = (i + 1) % c.n; // dumb neighbor
            long double oxi=cur.x[i], oyi=cur.y[i], oxj=cur.x[j], oyj=cur.y[j];
            long double dx = rng.rf2() * 0.3L * sc;
            long double dy = rng.rf2() * 0.3L * sc;
            cur.x[i]+=dx; cur.y[i]+=dy; 
            cur.x[j]+=dx; cur.y[j]+=dy;
            cur.upd(i); cur.upd(j);
            if (cur.hasOvl(i) || cur.hasOvl(j)) {
                cur.x[i]=oxi; cur.y[i]=oyi; 
                cur.x[j]=oxj; cur.y[j]=oyj; 
                cur.upd(i); cur.upd(j);
                valid = false;
            }
        }
        // 10. Swap Position
        else if (mt == 10 && c.n > 1) {
            int i = rng.ri(c.n);
            int j = rng.ri(c.n);
            Cfg old = cur;
            if (!swapTrees(cur, i, j)) {
                cur = old;
                valid = false;
            }
        }
        // Default: Small Jitter
        else {
            int i = rng.ri(c.n);
            long double ox=cur.x[i], oy=cur.y[i];
            cur.x[i] += rng.rf2() * 0.002L;
            cur.y[i] += rng.rf2() * 0.002L;
            cur.upd(i);
            if (cur.hasOvl(i)) { cur.x[i]=ox; cur.y[i]=oy; cur.upd(i); valid=false; }
        }

        // --- Acceptance Criterion ---
        if (!valid) {
            noImp++;
            // Cool down anyway
            T *= alpha;
            if (T < Tm) T = Tm;
            continue;
        }

        cur.updGlobal();
        long double ns = cur.side();
        long double delta = ns - cs;

        // Metropolis
        if (delta < 0 || rng.rf() < expl(-delta / T)) {
            cs = ns;
            if (ns < bs) {
                bs = ns;
                best = cur;
                noImp = 0;
            } else {
                noImp++;
            }
        } else {
            // Revert to best if rejected? Or prev?
            // Standard SA reverts to prev, here we simplify:
            // We kept 'cur' valid, so we just continue from 'cur' 
            // even if it's worse (accepted by probability).
            // But if we want to exploit best found so far:
            // Actually usually track 'best' separately.
            // If rejected, roll back 'cur' to 'prev_valid' (not implemented for speed).
            // Instead, we just drift.
            
            // To be safe against drifting too far bad:
            if (ns > bs * 1.1L) {
                cur = best; // Reset to best if we stray too far
                cs = bs;
            }
            noImp++;
        }

        // Restart heating if stuck
        if (noImp > 200) {
            T = min(T * 5.0L, T0);
            noImp = 0;
        }

        T *= alpha;
        if (T < Tm) T = Tm;
    }
    
    return best;
}

// Perturb: Kick the solution to escape local minima
Cfg perturb(Cfg c, long double str, FastRNG& rng) {
    Cfg original = c;
    int np = max(1, (int)(c.n * 0.08L + str * 3.0L));
    
    // 1. Random displacement
    for (int k = 0; k < np; k++) {
        int i = rng.ri(c.n);
        c.x[i] += rng.gaussian() * str * 0.5L;
        c.y[i] += rng.gaussian() * str * 0.5L;
        c.a[i] += rng.gaussian() * 30.0L;
        while(c.a[i]<0) c.a[i]+=360.0L; while(c.a[i]>=360.0L) c.a[i]-=360.0L;
    }
    c.updAll();
    
    // 2. Resolve overlaps quickly
    for (int iter = 0; iter < 150; iter++) {
        bool fixed = true;
        for (int i = 0; i < c.n; i++) {
            if (c.hasOvl(i)) {
                fixed = false;
                // Move away from center or random
                long double cx = (c.gx0+c.gx1)/2.0L, cy = (c.gy0+c.gy1)/2.0L;
                long double dx = c.x[i] - cx, dy = c.y[i] - cy;
                long double d = sqrtl(dx*dx + dy*dy);
                if (d > 1e-6L) {
                    c.x[i] += dx/d * 0.02L;
                    c.y[i] += dy/d * 0.02L;
                }
                c.a[i] += rng.rf2() * 15.0L;
                c.upd(i);
            }
        }
        if (fixed) break;
    }
    c.updGlobal();
    
    // If still invalid, revert to original
    if (c.anyOvl()) return original;
    return c;
}

// Main Optimization Routine (Parallel)
Cfg optimizeParallel(Cfg c, int iters, int restarts) {
    Cfg globalBest = c;
    long double globalBestSide = c.side();
    
    // Use OpenMP
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        // Separate RNG per thread
        FastRNG rng(42 + tid * 1000 + c.n * 77);
        
        Cfg localBest = c;
        long double localBestSide = c.side();

        #pragma omp for schedule(dynamic)
        for (int r = 0; r < restarts; r++) {
            Cfg start;
            
            // Strategy: 
            // r=0: Keep as is
            // r < restarts/2: Global rotation + perturbation
            // else: pure perturbation
            if (r == 0) {
                start = c;
            } else if (r % 4 == 0 && r < restarts/2) {
                // Try big rotation of entire cluster
                start = c;
                long double angleOffset = (r / 4) * 45.0L;
                for(int i=0; i<start.n; i++) {
                    start.a[i] += angleOffset;
                    while(start.a[i] >= 360.0L) start.a[i] -= 360.0L;
                }
                start.updAll();
                if(start.anyOvl()) {
                    start = perturb(c, 0.02L + 0.02L * (r%8), rng);
                    if (start.anyOvl()) continue; // Skip if cant fix
                }
            } else {
                start = perturb(c, 0.02L + 0.02L * (r%8), rng);
                if (start.anyOvl()) continue;
            }

            // Run SA
            uint64_t seed = 42 + r * 1000 + tid * 100000 + c.n;
            Cfg o = sa_opt(start, iters, 3.0L, 0.0000005L, seed);
            
            // Refine
            o = squeeze(o);
            o = compaction(o, 50);
            o = localSearch(o, 80);

            if (!o.anyOvl() && o.side() < localBestSide) {
                localBestSide = o.side();
                localBest = o;
            }
        }
        
        // Merge to global
        #pragma omp critical
        {
            if (!localBest.anyOvl() && localBestSide < globalBestSide) {
                globalBestSide = localBestSide;
                globalBest = localBest;
            }
        }
    }

    // Final polish
    globalBest = squeeze(globalBest);
    globalBest = compaction(globalBest, 80);
    globalBest = localSearch(globalBest, 150);

    if (globalBest.anyOvl()) return c; // Safety fallback
    return globalBest;
}

// --- I/O ---
map<int, Cfg> loadCSV(const string& fn) {
    map<int, Cfg> cfg;
    ifstream f(fn);
    if (!f) return cfg;
    string ln;
    getline(f, ln); // Skip header

    // Temporary storage: n -> list of {idx, x, y, deg}
    map<int, vector<tuple<int, long double, long double, long double>>> data;

    while (getline(f, ln)) {
        if (ln.empty()) continue;
        // Parse line: id,x,y,deg
        // id format: NNN_idx (e.g., 045_2)
        size_t p1 = ln.find(',');
        size_t p2 = ln.find(',', p1 + 1);
        size_t p3 = ln.find(',', p2 + 1);
        
        string id_str = ln.substr(0, p1);
        string x_str = ln.substr(p1 + 1, p2 - p1 - 1);
        string y_str = ln.substr(p2 + 1, p3 - p2 - 1);
        string deg_str = ln.substr(p3 + 1);

        // Remove 's' prefix
        if (!x_str.empty() && x_str[0] == 's') x_str = x_str.substr(1);
        if (!y_str.empty() && y_str[0] == 's') y_str = y_str.substr(1);
        if (!deg_str.empty() && deg_str[0] == 's') deg_str = deg_str.substr(1);

        int n = stoi(id_str.substr(0, 3));
        int idx = stoi(id_str.substr(4));
        
        data[n].push_back({idx, stold(x_str), stold(y_str), stold(deg_str)});
    }

    // Build Cfg objects
    for (auto& [n, vec] : data) {
        Cfg c;
        c.n = n;
        for (auto& [i, x, y, d] : vec) {
            if (i < MAX_N) {
                c.x[i] = x;
                c.y[i] = y;
                c.a[i] = d;
            }
        }
        c.updAll();
        cfg[n] = c;
    }
    return cfg;
}

void saveCSV(const string& fn, const map<int, Cfg>& cfg) {
    ofstream f(fn);
    f << fixed << setprecision(17);
    f << "id,x,y,deg\n";
    
    // Output 1 to 200 sorted
    for (int n = 1; n <= 200; n++) {
        if (cfg.count(n)) {
            const Cfg& c = cfg.at(n);
            for (int i = 0; i < n; i++) {
                f << setfill('0') << setw(3) << n << "_" << i 
                  << ",s" << c.x[i] 
                  << ",s" << c.y[i] 
                  << ",s" << c.a[i] << "\n";
            }
        }
    }
}

// --- Main ---
int main(int argc, char** argv) {
    string inFile = "submission.csv";
    string outFile = "submission_optimized.csv";
    int iters = 15000;
    int restarts = 16;

    // Read ENV for group number
    const char* envGroup = getenv("GROUP_NUMBER");
    int targetN = -1;
    if (envGroup) {
        targetN = stoi(envGroup);
    } else {
        printf("Error: GROUP_NUMBER env var not set.\n");
        return 1;
    }

    // CLI args
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "-i" && i+1 < argc) inFile = argv[++i];
        else if (a == "-o" && i+1 < argc) outFile = argv[++i];
        else if (a == "-n" && i+1 < argc) iters = stoi(argv[++i]);
        else if (a == "-r" && i+1 < argc) restarts = stoi(argv[++i]);
    }

    // printf("Processing N=%d. Iters=%d, Restarts=%d\n", targetN, iters, restarts);
    
    // Load
    auto allCfg = loadCSV(inFile);
    if (!allCfg.count(targetN)) {
        printf("Group %d not found in CSV.\n", targetN);
        return 1;
    }

    Cfg start = allCfg[targetN];
    long double scoreStart = start.score();

    // Optimize
    Cfg end = optimizeParallel(start, iters, restarts);
    long double scoreEnd = end.score();

    // Report
    if (!start.anyOvl() && end.anyOvl()) {
        printf("WARNING: Result has overlap, keeping original.\n");
        end = start;
    } else if (scoreEnd < scoreStart - 1e-14L) {
        long double imp = (scoreStart - scoreEnd) / scoreStart * 100.0L;
        printf("n=%d Improvement: %.6Lf%% (%.6Lf -> %.6Lf)\n", targetN, imp, scoreStart, scoreEnd);
    } else {
        // printf("n=%d No improvement.\n", targetN);
        end = start; // Keep original if no gain
    }

    // Save
    allCfg[targetN] = end;
    saveCSV(outFile, allCfg);

    return 0;
}