#!/usr/bin/env python3
"""
Path-horizon MPC (CasADi + IPOPT) for unicycle in ODOM frame.

- Subscribes: /drawn_plan  (nav_msgs/Path)
- Subscribes: /odom        (nav_msgs/Odometry)
- Subscribes: /scan        (sensor_msgs/LaserScan)
- Publishes : /cmd_vel     (geometry_msgs/Twist)

AGREGADO: Métricas de desempeño (logging automático)
  - CTE: Cross-Track Error (distancia perpendicular al path)
  - PFE: Path Following Error (distancia al punto de referencia)
  - ATE: Along-Track Error (progreso en el path)
  - Obstacle violations: Conteo de infracciones de d_safe

Las métricas se registran automáticamente cada N ticks en los logs.
"""

import math
import numpy as np
import casadi as ca
from collections import deque

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan


# ─────────────────────────── MÉTRICAS ────────────────────────────

class PathMetrics:
    """Tracking de métricas de path-following (AGREGADO MINIMAL)."""
    
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.cte_history = deque(maxlen=window_size)
        self.pfe_history = deque(maxlen=window_size)
        self.ate_history = deque(maxlen=window_size)
        self.obs_violations = 0
        self.total_ticks = 0
        
    def update(self, robot_x, robot_y, path_xy, ref_point, d_safe, nearest_obs_dist):
        """Update metrics. Llamar cada tick."""
        self.total_ticks += 1
        
        # CTE: distancia perpendicular
        cte = self._compute_cte(robot_x, robot_y, path_xy)
        self.cte_history.append(cte)
        
        # PFE: distancia al punto de referencia
        pfe = math.hypot(ref_point[0] - robot_x, ref_point[1] - robot_y)
        self.pfe_history.append(pfe)
        
        # ATE: progreso en el path
        ate = self._compute_ate(robot_x, robot_y, path_xy)
        self.ate_history.append(ate)
        
        # Violaciones
        if nearest_obs_dist < d_safe:
            self.obs_violations += 1
    
    def _compute_cte(self, rx, ry, path_xy):
        """Perpendicular distance to path."""
        if len(path_xy) < 2:
            return 0.0
        min_dist = float('inf')
        for i in range(len(path_xy) - 1):
            x1, y1 = path_xy[i]
            x2, y2 = path_xy[i + 1]
            dx, dy = x2 - x1, y2 - y1
            len_sq = dx*dx + dy*dy
            if len_sq < 1e-8:
                dist = math.hypot(rx - x1, ry - y1)
            else:
                t = max(0.0, min(1.0, ((rx - x1)*dx + (ry - y1)*dy) / len_sq))
                px, py = x1 + t * dx, y1 + t * dy
                dist = math.hypot(rx - px, ry - py)
            min_dist = min(min_dist, dist)
        return min_dist if min_dist != float('inf') else 0.0
    
    def _compute_ate(self, rx, ry, path_xy):
        """Accumulated distance along path to closest point."""
        if len(path_xy) < 2:
            return 0.0
        closest_idx = 0
        min_dist = float('inf')
        for i, (px, py) in enumerate(path_xy):
            dist = math.hypot(rx - px, ry - py)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        ate = 0.0
        for i in range(closest_idx):
            x1, y1 = path_xy[i]
            x2, y2 = path_xy[i + 1]
            ate += math.hypot(x2 - x1, y2 - y1)
        return ate
    
    def get_stats(self):
        """Obtain current statistics."""
        if len(self.cte_history) == 0:
            return None
        cte_arr = np.array(self.cte_history)
        pfe_arr = np.array(self.pfe_history)
        ate_arr = np.array(self.ate_history)
        return {
            "cte_avg": float(np.mean(cte_arr)),
            "cte_max": float(np.max(cte_arr)),
            "cte_min": float(np.min(cte_arr)),
            "cte_std": float(np.std(cte_arr)),
            "pfe_avg": float(np.mean(pfe_arr)),
            "pfe_max": float(np.max(pfe_arr)),
            "pfe_min": float(np.min(pfe_arr)),
            "pfe_std": float(np.std(pfe_arr)),
            "ate_avg": float(np.mean(ate_arr)),
            "ate_max": float(np.max(ate_arr)),
            "obs_violations": self.obs_violations,
            "violation_rate": float(self.obs_violations) / max(1, self.total_ticks),
        }
    
    def reset(self):
        """Reset for new trajectory."""
        self.cte_history.clear()
        self.pfe_history.clear()
        self.ate_history.clear()
        self.obs_violations = 0
        self.total_ticks = 0


# ─────────────────────────── utils ───────────────────────────

def yaw_from_quat(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_to_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ─────────────────────────── node ────────────────────────────

class PathMPC(Node):
    def __init__(self):
        super().__init__("path_mpc_casadi")

        # ── MPC params ──
        self.declare_parameter("dt",            0.1)
        self.declare_parameter("N",             15)
        self.declare_parameter("v_min",         -0.3)
        self.declare_parameter("v_max",         0.4)
        self.declare_parameter("w_min",        -2.0)
        self.declare_parameter("w_max",         2.0)
        self.declare_parameter("ipopt_verbose", False)
        self.declare_parameter("log_every",     10)
        self.declare_parameter("metrics_every", 20)
        self.declare_parameter("stride",        1)
        self.declare_parameter("min_ref_step",  0.02)
        self.declare_parameter("stop_if_far",   3.0)
        self.declare_parameter("slowdown_dist", 0.10)
        self.declare_parameter("lookahead_pts", 2)

        # ── Obstacle avoidance params ──
        self.declare_parameter("K_obs",         20)
        self.declare_parameter("d_safe",        0.2)
        self.declare_parameter("w_obs",         100000.0)
        self.declare_parameter("obs_range_max", 3.0)

        self.dt            = float(self.get_parameter("dt").value)
        self.N             = int(self.get_parameter("N").value)
        self.v_min         = float(self.get_parameter("v_min").value)
        self.v_max         = float(self.get_parameter("v_max").value)
        self.w_min         = float(self.get_parameter("w_min").value)
        self.w_max         = float(self.get_parameter("w_max").value)
        self.ipopt_verbose = bool(self.get_parameter("ipopt_verbose").value)
        self.log_every     = int(self.get_parameter("log_every").value)
        self.metrics_every = int(self.get_parameter("metrics_every").value)
        self.stride        = int(self.get_parameter("stride").value)
        self.min_ref_step  = float(self.get_parameter("min_ref_step").value)
        self.stop_if_far   = float(self.get_parameter("stop_if_far").value)
        self.slowdown_dist = float(self.get_parameter("slowdown_dist").value)
        self.lookahead_pts = int(self.get_parameter("lookahead_pts").value)
        self.K_obs         = int(self.get_parameter("K_obs").value)
        self.d_safe        = float(self.get_parameter("d_safe").value)
        self.w_obs         = float(self.get_parameter("w_obs").value)
        self.obs_range_max = float(self.get_parameter("obs_range_max").value)

        # ── Weights ──
        self.Q  = np.diag([8.0, 8.0, 0.2])
        self.R  = np.diag([0.1, 2.0])
        self.Rd = np.diag([0.5, 4.0])

        # ── ROS I/O ──
        self.sub_path = self.create_subscription(Path,      "/drawn_plan", self.path_cb, 10)
        self.sub_odom = self.create_subscription(Odometry,  "/odom",       self.odom_cb, 20)
        self.sub_scan = self.create_subscription(LaserScan, "/scan",       self.scan_cb, 10)
        self.pub_cmd  = self.create_publisher(Twist, "/cmd_vel", 10)

        # ── State ──
        self.have_pose = False
        self.have_path = False
        self.rx  = 0.0
        self.ry  = 0.0
        self.rth = 0.0

        self.path_xy          = []
        self.u_prev           = np.zeros(2, dtype=float)
        self.obstacles        = [(1e4, 1e4)] * self.K_obs
        self.nearest_obs_dist = 99.0

        self.tick_count  = 0
        self.last_status = ""
        self.last_cmd    = (0.0, 0.0)

        # ── AGREG: Métricas ──
        self.metrics = PathMetrics(window_size=100)

        self.solver, self.struct = self.build_solver()
        self.timer = self.create_timer(self.dt, self.tick)

        self.get_logger().info(
            "Path MPC ready.\n"
            f"- dt={self.dt}  N={self.N}  stride={self.stride}  lookahead={self.lookahead_pts}\n"
            f"- v[{self.v_min:+.2f},{self.v_max:+.2f}]  w[{self.w_min:+.2f},{self.w_max:+.2f}]\n"
            f"- K_obs={self.K_obs} sectors  d_safe={self.d_safe}m  w_obs={self.w_obs}\n"
            f"- obs_range_max={self.obs_range_max}m\n"
            "Waiting for /odom, /drawn_plan and /scan..."
        )

    # ──────────────────────── callbacks ──────────────────────────

    def path_cb(self, msg: Path):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        if len(pts) >= 2:
            pts += [pts[-1]] * (self.N + self.lookahead_pts + 2)
        self.path_xy   = pts
        self.have_path = (len(pts) >= 2)
        self.get_logger().warn(f"PATH: n={len(pts)} frame='{msg.header.frame_id}'")
        # AGREG: Reset métricas
        self.metrics.reset()

    def odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.rx  = float(p.x)
        self.ry  = float(p.y)
        self.rth = yaw_from_quat(q)
        self.have_pose = True

    def scan_cb(self, msg: LaserScan):
        """
        Angular binning: divide 360° into K sectors.
        Keep the closest valid LiDAR point per sector.
        Transform each point from base_link to odom frame.
        """
        if not self.have_pose:
            return

        K           = self.K_obs
        sector_size = (2.0 * math.pi) / K
        cos_th      = math.cos(self.rth)
        sin_th      = math.sin(self.rth)

        slots = [None] * K

        angle = msg.angle_min
        for r in msg.ranges:
            if msg.range_min < r < min(msg.range_max, self.obs_range_max):
                lx = r * math.cos(angle)
                ly = r * math.sin(angle)
                ox = self.rx + lx * cos_th - ly * sin_th
                oy = self.ry + lx * sin_th + ly * cos_th
                d  = math.hypot(lx, ly)

                sector = int(((angle % (2.0 * math.pi)) / sector_size)) % K
                if slots[sector] is None or d < slots[sector][0]:
                    slots[sector] = (d, ox, oy)

            angle += msg.angle_increment

        obs     = []
        nearest = 99.0
        for s in slots:
            if s is not None:
                obs.append((s[1], s[2]))
                nearest = min(nearest, s[0])
            else:
                obs.append((1e4, 1e4))

        self.obstacles        = obs
        self.nearest_obs_dist = nearest

    # ──────────────────────── publish ────────────────────────────

    def publish_cmd(self, v, w, reason=""):
        m = Twist()
        m.linear.x  = float(v)
        m.angular.z = float(w)
        self.pub_cmd.publish(m)
        if abs(v - self.last_cmd[0]) > 1e-3 or abs(w - self.last_cmd[1]) > 1e-3:
            tag = f" [{reason}]" if reason else ""
            self.get_logger().info(f"CMD{tag}: v={v:.3f} w={w:.3f}")
        self.last_cmd = (v, w)

    # ──────────────────────── packing helpers ────────────────────

    def pack_X_colmajor(self, X):
        nx, ncols = X.shape
        out = np.zeros(nx * ncols, dtype=float)
        t = 0
        for k in range(ncols):
            for i in range(nx):
                out[t] = float(X[i, k]); t += 1
        return out

    def pack_U_interleaved(self, U):
        nu, ncols = U.shape
        out = np.zeros(nu * ncols, dtype=float)
        t = 0
        for k in range(ncols):
            for i in range(nu):
                out[t] = float(U[i, k]); t += 1
        return out

    # ──────────────────────── solver build ───────────────────────

    def build_solver(self):
        nx, nu, N, K = 3, 2, self.N, self.K_obs
        dt    = self.dt
        d2    = self.d_safe ** 2
        w_obs = self.w_obs

        X = ca.SX.sym("X", nx, N + 1)
        U = ca.SX.sym("U", nu, N)

        P      = ca.SX.sym("P", 3 + 3*N + 2 + 2*K)
        x0     = P[0:3]
        ref    = ca.reshape(P[3 : 3 + 3*N], 3, N)
        u_prev = P[3 + 3*N     : 3 + 3*N + 2]
        obs    = ca.reshape(P[3 + 3*N + 2 : 3 + 3*N + 2 + 2*K], 2, K)

        Q  = ca.DM(self.Q)
        R  = ca.DM(self.R)
        Rd = ca.DM(self.Rd)

        def f(x, u):
            """Unicycle Euler integration."""
            th = x[2]; v = u[0]; w = u[1]
            return ca.vertcat(
                x[0] + v * ca.cos(th) * dt,
                x[1] + v * ca.sin(th) * dt,
                x[2] + w * dt
            )

        obj = 0
        g   = []

        g.append(X[:, 0] - x0)

        for k in range(N):
            e   = X[:, k] - ref[:, k]
            obj += ca.mtimes([e.T, Q, e]) + ca.mtimes([U[:, k].T, R, U[:, k]])

            du   = (U[:, k] - u_prev) if k == 0 else (U[:, k] - U[:, k-1])
            obj += ca.mtimes([du.T, Rd, du])

            g.append(X[:, k+1] - f(X[:, k], U[:, k]))

            for j in range(K):
                dx        = X[0, k] - obs[0, j]
                dy        = X[1, k] - obs[1, j]
                dist_sq   = dx**2 + dy**2
                violation = d2 - dist_sq
                obj      += w_obs * ca.fmax(0.0, violation)**2

        g = ca.vertcat(*g)

        U_pack = ca.vertcat(*[U[:, k] for k in range(N)])
        OPT    = ca.vertcat(ca.reshape(X, -1, 1), U_pack)
        nlp    = {"x": OPT, "f": obj, "g": g, "p": P}

        opts = {
            "ipopt.print_level":    5 if self.ipopt_verbose else 0,
            "print_time":           1 if self.ipopt_verbose else 0,
            "ipopt.sb":             "no" if self.ipopt_verbose else "yes",
            "ipopt.max_iter":       100,
            "ipopt.tol":            1e-3,
            "ipopt.acceptable_tol": 1e-2,
        }

        solver = ca.nlpsol("solver", "ipopt", nlp, opts)

        n_eq = nx + N * nx
        lbg  = np.zeros(n_eq)
        ubg  = np.zeros(n_eq)

        nX  = nx * (N + 1)
        nU  = nu * N
        lbx = -1e20 * np.ones(nX + nU)
        ubx =  1e20 * np.ones(nX + nU)

        u_start = nX
        for k in range(N):
            lbx[u_start + 2*k + 0] = self.v_min
            ubx[u_start + 2*k + 0] = self.v_max
            lbx[u_start + 2*k + 1] = self.w_min
            ubx[u_start + 2*k + 1] = self.w_max

        return solver, {
            "nx": nx, "nu": nu, "N": N,
            "lbx": lbx, "ubx": ubx,
            "lbg": lbg, "ubg": ubg,
        }

    # ──────────────────────── reference horizon ──────────────────

    def closest_path_index(self):
        pts = self.path_xy
        dx  = np.array([px - self.rx for (px, py) in pts], dtype=float)
        dy  = np.array([py - self.ry for (px, py) in pts], dtype=float)
        d2  = dx*dx + dy*dy
        i0  = int(np.argmin(d2))
        return i0, float(math.sqrt(d2[i0]))

    def build_ref_horizon(self):
        pts = self.path_xy
        if len(pts) < 2:
            return None

        i_closest, d_path = self.closest_path_index()
        if d_path > self.stop_if_far:
            return None

        i0     = min(i_closest + max(0, self.lookahead_pts), len(pts) - 1)
        stride = max(1, self.stride)

        ref_xy = []
        idx    = i0
        for _ in range(self.N):
            ref_xy.append(pts[idx])
            idx = min(idx + stride, len(pts) - 1)

        ref       = np.zeros((self.N, 3), dtype=float)
        bad_steps = 0

        for k in range(self.N):
            xk, yk   = ref_xy[k]
            xk2, yk2 = ref_xy[k + 1] if k < self.N - 1 else ref_xy[k]

            if math.hypot(xk2 - xk, yk2 - yk) < self.min_ref_step:
                thk = ref[k-1, 2] if k > 0 else self.rth
                bad_steps += 1
            else:
                thk = math.atan2(yk2 - yk, xk2 - xk)

            ref[k, :] = [xk, yk, thk]

        if bad_steps >= self.N:
            return None

        d_ref0   = float(math.hypot(ref[0, 0] - self.rx, ref[0, 1] - self.ry))
        end_x, end_y = pts[-1]
        d_to_end = float(math.hypot(end_x - self.rx, end_y - self.ry))

        return ref, {
            "i_closest": i_closest, "i0":      i0,
            "d_path":    d_path,    "d_ref0":  d_ref0,
            "d_to_end":  d_to_end,  "stride":  stride,
            "ref0":      ref[0, :].copy(),
            "refN":      ref[-1, :].copy(),
        }

    # ──────────────────────── main loop ──────────────────────────

    def tick(self):
        self.tick_count += 1

        status = (f"pose={'OK' if self.have_pose else 'NO'} "
                  f"path={'OK' if self.have_path else 'NO'} "
                  f"n={len(self.path_xy)}")
        if status != self.last_status:
            self.get_logger().warn(f"STATUS: {status}")
            self.last_status = status

        if not self.have_pose or not self.have_path:
            self.publish_cmd(0.0, 0.0, reason="HOLD(waiting)")
            return

        if len(self.path_xy) >= self.N + 2:
            end_x, end_y = self.path_xy[-(self.N + 1)]
            if math.hypot(end_x - self.rx, end_y - self.ry) < 0.12:
                self.publish_cmd(0.0, 0.0, reason="GOAL_REACHED")
                # AGREG: Log final metrics
                if self.tick_count % self.metrics_every == 0:
                    self._log_metrics("GOAL_REACHED")
                self.metrics.reset()
                return

        out = self.build_ref_horizon()
        if out is None:
            self.publish_cmd(0.0, 0.0, reason="HOLD(bad_ref)")
            if self.tick_count % self.log_every == 0:
                i0, d_path = self.closest_path_index() if self.have_path else (-1, float("nan"))
                self.get_logger().warn(
                    f"tick={self.tick_count} HOLD(bad_ref) "
                    f"d_path={d_path:.2f} i_closest={i0}")
            return

        ref, info = out

        x0       = np.array([self.rx, self.ry, self.rth], dtype=float)
        obs_flat = np.array(self.obstacles, dtype=float).reshape(-1)
        p        = np.concatenate([x0, ref.reshape(-1), self.u_prev, obs_flat])

        nx, nu, N = self.struct["nx"], self.struct["nu"], self.struct["N"]

        X_guess = np.zeros((nx, N + 1), dtype=float)
        X_guess[:, 0] = x0
        for k in range(N):
            X_guess[:, k + 1] = ref[k, :]

        x_init = np.concatenate([
            self.pack_X_colmajor(X_guess),
            self.pack_U_interleaved(np.tile(self.u_prev.reshape(2, 1), (1, N)))
        ])

        t0 = self.get_clock().now().nanoseconds
        try:
            sol = self.solver(
                x0=x_init, p=p,
                lbx=self.struct["lbx"], ubx=self.struct["ubx"],
                lbg=self.struct["lbg"], ubg=self.struct["ubg"],
            )
        except Exception as e:
            self.get_logger().error(f"SOLVER EXCEPTION: {e}")
            self.publish_cmd(0.0, 0.0, reason="HOLD(exception)")
            return

        solve_ms = (self.get_clock().now().nanoseconds - t0) / 1e6
        stats    = self.solver.stats()
        ok       = bool(stats.get("success", False))
        rs       = stats.get("return_status", "UNKNOWN")

        if not ok:
            self.get_logger().error(f"IPOPT FAIL: {rs}  solve={solve_ms:.1f}ms")
            self.publish_cmd(0.0, 0.0, reason="HOLD(ipopt_fail)")
            return

        u_flat = np.array(sol["x"]).flatten()[nx * (N + 1):]
        v      = float(u_flat[0])
        w      = float(u_flat[1])

        if info["d_to_end"] < self.slowdown_dist:
            a = clamp(info["d_to_end"] / max(self.slowdown_dist, 1e-6), 0.0, 1.0)
            v *= a

        self.u_prev[:] = [v, w]
        self.publish_cmd(v, w, reason="MPC")

        # ── AGREG: Update metrics ──
        if self.have_path:
            self.metrics.update(
                self.rx, self.ry,
                self.path_xy,
                info["ref0"],
                self.d_safe,
                self.nearest_obs_dist
            )

        if self.tick_count % self.log_every == 0:
            bearing = math.atan2(info["ref0"][1] - self.ry, info["ref0"][0] - self.rx)
            e_th    = wrap_to_pi(bearing - self.rth)
            show_k  = min(5, N)
            pairs   = [(float(u_flat[2*k]), float(u_flat[2*k+1])) for k in range(show_k)]
            u_txt   = " ".join([f"({vk:+.2f},{wk:+.2f})" for vk, wk in pairs])

            self.get_logger().info(
                f"tick={self.tick_count} ok={rs} solve={solve_ms:.1f}ms | "
                f"pose=({self.rx:.2f},{self.ry:.2f},th={self.rth:.2f}) | "
                f"i_closest={info['i_closest']}/{len(self.path_xy)-1} "
                f"i0={info['i0']} d_path={info['d_path']:.2f} | "
                f"ref0=({info['ref0'][0]:.2f},{info['ref0'][1]:.2f}) "
                f"d_ref0={info['d_ref0']:.2f} | "
                f"bearing={bearing:+.2f} e_th={e_th:+.2f} | "
                f"cmd(v={v:.3f},w={w:.3f}) | "
                f"u*[0:{show_k-1}]={u_txt} | "
                f"v[{np.min(u_flat[0::2]):+.2f},{np.max(u_flat[0::2]):+.2f}] "
                f"w[{np.min(u_flat[1::2]):+.2f},{np.max(u_flat[1::2]):+.2f}] | "
                f"nearest_obs={self.nearest_obs_dist:.2f}m d_safe={self.d_safe}m"
            )

        # ── AGREG: Log metrics periodically ──
        if self.tick_count % self.metrics_every == 0:
            self._log_metrics("PERIODIC")

    def _log_metrics(self, context=""):
        """Log metrics to console."""
        stats = self.metrics.get_stats()
        if stats is None:
            return
        
        context_str = f" [{context}]" if context else ""
        self.get_logger().info(
            f"METRICS{context_str} tick={self.tick_count} | "
            f"CTE(m)=[avg={stats['cte_avg']:.5f} max={stats['cte_max']:.5f} "
            f"min={stats['cte_min']:.5f} std={stats['cte_std']:.5f}] | "
            f"PFE(m)=[avg={stats['pfe_avg']:.5f} max={stats['pfe_max']:.5f} "
            f"min={stats['pfe_min']:.5f} std={stats['pfe_std']:.5f}] | "
            f"ATE(m)=[avg={stats['ate_avg']:.5f} max={stats['ate_max']:.5f}] | "
            f"ObsViolations(count)={stats['obs_violations']} "
            f"(rate={stats['violation_rate']:.6f})"
        )


def main():
    rclpy.init()
    node = PathMPC()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()