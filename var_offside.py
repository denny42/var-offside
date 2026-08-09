#!/usr/bin/env python3
"""
var_offside.py — 单机位 VAR 越位线矢量计算工具

原理:
  与球门线平行的所有 3D 直线在图像中共享一个消失点 V(灭点)。
  程序对配置里给定的平行参照线(球门横梁、画在草地上的球门线等)做
  亚像素脊线追踪 + 稳健总体最小二乘拟合,联合解出 V;
  过防守队员触地点 D 的越位线即图像直线 V×D(齐次坐标叉积),
  进攻队员触地点 A 在该线的哪一侧用符号判定,全程矢量运算。
  蒙特卡洛(对拟合点自助重采样 + 球员点位加噪)给出判罚置信度。

用法:
  python var_offside.py config.json [--mc 4000] [--out overlay.png]
  python var_offside.py config.json --pick [--image frame.png]
      交互取点(需要 GUI):引导式流程,取完自动写入 config.json 并可当场计算。
      窗口用工具栏放大镜缩放到细节,再点一次放大镜退出缩放模式后左键取点;
      右键撤销上一点,回车结束当前一组。
"""
import argparse
import json
import sys

import cv2
import numpy as np


# ---------------------------------------------------------------- tracing

def _matched_kernel(barw):
    k = np.ones(2 * barw + 1)
    k[: barw // 2 + 1] = -1
    k[-(barw // 2 + 1):] = -1
    return k - k.mean()


def trace_ridge(feat, anchors, axis="h", win=5, barw=4, minc=5.0, step=1,
                ranges=None):
    """沿 anchors 折线附近做匹配滤波脊线追踪,返回亚像素点集 Nx2。
    axis='h' 逐列扫描近水平线;axis='v' 逐行扫描近竖直线。
    ranges: [[a,b],...] 只在这些区间追踪(跳过遮挡)。"""
    H, W = feat.shape
    a = np.asarray(anchors, float)
    k = _matched_kernel(barw)
    pts = []
    if axis == "h":
        g_in, g_out = a[:, 0], a[:, 1]
        lo_all, hi_all = int(a[:, 0].min()), int(a[:, 0].max())
    else:
        g_in, g_out = a[:, 1], a[:, 0]
        lo_all, hi_all = int(a[:, 1].min()), int(a[:, 1].max())
    order = np.argsort(g_in)
    g_in, g_out = g_in[order], g_out[order]
    spans = ranges if ranges else [[lo_all, hi_all]]
    for s0, s1 in spans:
        for t in range(int(s0), int(s1) + 1, step):
            c = np.interp(t, g_in, g_out)
            lo, hi = int(round(c - win)), int(round(c + win))
            if lo < barw + 1:
                continue
            if axis == "h":
                if hi >= H - barw - 1 or not (0 <= t < W):
                    continue
                prof = feat[lo - barw: hi + barw + 1, t]
            else:
                if hi >= W - barw - 1 or not (0 <= t < H):
                    continue
                prof = feat[t, lo - barw: hi + barw + 1]
            resp = np.convolve(prof, k[::-1], mode="valid")
            if len(resp) < 3:
                continue
            i = int(np.argmax(resp))
            if resp[i] - np.median(resp) < minc:
                continue
            if 1 <= i < len(resp) - 1:
                den = resp[i - 1] - 2 * resp[i] + resp[i + 1]
                d = float(np.clip((resp[i - 1] - resp[i + 1]) / (2 * den + 1e-9), -1, 1))
            else:
                d = 0.0
            p = (t, lo + i + d) if axis == "h" else (lo + i + d, t)
            pts.append(p)
    return np.array(pts)


def robust_fit(pts, tol=1.0, iters=3):
    """稳健 TLS 直线拟合。返回 dict(线的齐次表示、方向、残差、内点)。"""
    keep = np.asarray(pts, float)
    if len(keep) < 8:
        return None
    for _ in range(iters):
        c = keep.mean(axis=0)
        _, _, vt = np.linalg.svd(keep - c, full_matrices=False)
        r = (keep - c) @ vt[1]
        mad = np.median(np.abs(r)) + 1e-6
        m = np.abs(r) < max(tol, 3.5 * mad)
        if m.sum() < 8:
            break
        keep = keep[m]
    c = keep.mean(axis=0)
    _, _, vt = np.linalg.svd(keep - c, full_matrices=False)
    d = vt[0] if vt[0][0] > 0 else -vt[0]
    r = (keep - c) @ vt[1]
    n = np.array([-d[1], d[0]])
    return dict(c=c, d=d, line=np.array([n[0], n[1], -n @ c]),
                rms=float(np.sqrt((r ** 2).mean())), pts=keep,
                slope=float(d[1] / d[0]) if abs(d[0]) > 1e-9 else np.inf)


# ---------------------------------------------------------------- VP solve

def solve_vp(fits):
    """联合求消失点:最小化 v 到各拟合线的加权距离平方(SVD 零空间)。"""
    L = []
    for f in fits:
        l = f["line"].copy()
        l /= np.hypot(l[0], l[1])          # 法向归一 -> 残差即像素距离
        w = np.sqrt(len(f["pts"])) / max(f["rms"], 0.2)
        L.append(w * l)
    L = np.array(L)
    _, _, vt = np.linalg.svd(L)
    v = vt[-1]
    if abs(v[2]) < 1e-12:
        return None, None
    vp = v[:2] / v[2]
    resid = [float(abs(l @ np.array([vp[0], vp[1], 1.0])) / np.hypot(l[0], l[1]))
             for l in (f["line"] for f in fits)]
    return vp, resid


def depth_slope(vp, p):
    """点 p 所在横线(过 VP)的斜率;所有点需在 VP 同侧,斜率单调对应纵深。"""
    return (p[1] - vp[1]) / (p[0] - vp[0])


def signed_margin_px(vp, p_def, p_atk, p_goal):
    """进攻点相对防守越位线的带符号距离(px),正 = 越位(更靠近球门线)。"""
    u = np.array([p_def[0] - vp[0], p_def[1] - vp[1]])
    u /= np.linalg.norm(u)
    def side(p):
        w = np.array([p[0] - vp[0], p[1] - vp[1]])
        return u[0] * w[1] - u[1] * w[0]
    s_a, s_g = side(p_atk), side(p_goal)
    dist = abs(s_a)
    return dist if s_a * s_g > 0 else -dist


# ---------------------------------------------------------------- pipeline

def build_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float64)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white = val * (1 - sat / 255.0)
    yellow = np.where((hue > 12) & (hue < 42) & (sat > 55) & (val > 90),
                      sat * val / 255.0, 0.0)
    yellow = cv2.GaussianBlur(yellow, (3, 3), 0)
    return {"white": white, "yellow": yellow,
            "gray": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)}


def run(cfg, mc_iters, out_path, seed=7):
    img = cv2.imread(cfg["image"])
    if img is None:
        sys.exit(f"无法读取图像 {cfg['image']}")
    feats = build_features(img)

    # 1. 追踪并拟合平行参照线
    fits, report = [], []
    for spec in cfg["parallel_lines"]:
        pts = trace_ridge(feats[spec.get("feature", "white")], spec["anchors"],
                          axis=spec.get("axis", "h"), win=spec.get("win", 5),
                          barw=spec.get("barw", 4), minc=spec.get("minc", 5.0),
                          ranges=spec.get("ranges"))
        f = robust_fit(pts)
        if f is None:
            report.append((spec["name"], 0, None, None, "追踪失败,弃用"))
            continue
        f["name"] = spec["name"]
        f["check_only"] = spec.get("check_only", False)
        report.append((spec["name"], len(f["pts"]), f["rms"], f["slope"],
                       "仅校验" if f["check_only"] else "参与拟合"))
        fits.append(f)

    solve_set = [f for f in fits if not f["check_only"]]
    if len(solve_set) < 2:
        sys.exit("有效平行参照线不足 2 条")
    vp, resid = solve_vp(solve_set)
    print("=== 参照线拟合 ===")
    for nm, n, rms, slope, note in report:
        if rms is None:
            print(f"  {nm:22s} {note}")
        else:
            print(f"  {nm:22s} n={n:3d} rms={rms:4.2f}px slope={slope:+.4f} [{note}]")
    print(f"\n消失点 VP = ({vp[0]:.1f}, {vp[1]:.1f}) ; 各线到 VP 距离残差 = "
          + ", ".join(f"{r:.2f}px" for r in resid))
    for f in fits:
        if f["check_only"]:
            l = f["line"] / np.hypot(f["line"][0], f["line"][1])
            d = float(abs(l @ np.array([vp[0], vp[1], 1.0])))
            print(f"  校验线 {f['name']}: 到 VP 距离 {d:.1f}px "
                  f"({'一致 ✓' if d < 25 else '不一致,与该方向不平行'})")

    # 2. 球员候选点 -> 各自最靠近球门线的部位(与 VP 在哪一侧无关)
    p_goal = np.array(cfg["goal_ref"], float)
    ang_goal = np.arctan(depth_slope(vp, p_goal))
    def depth_key(p):
        """到球门线的角距离,越小越靠近球门线。"""
        return abs(np.arctan(depth_slope(vp, np.asarray(p, float))) - ang_goal)
    def best_point(cands):
        best = min(cands, key=lambda c: depth_key(c["pt"]))
        return np.array(best["pt"], float), best["name"]
    p_def, def_nm = best_point(cfg["defender"]["candidates"])
    p_atk, atk_nm = best_point(cfg["attacker"]["candidates"])

    margin = signed_margin_px(vp, p_def, p_atk, p_goal)
    ppm = cfg.get("px_per_m_at_attacker", None)

    # 3. 纵深排序表(球 + 其他登记点)
    extras = [(e["name"], np.array(e["pt"], float)) for e in cfg.get("extra_points", [])]
    table = [("球门线参考点", p_goal),
             (f"防守方[{cfg['defender']['name']}:{def_nm}]", p_def),
             (f"进攻方[{cfg['attacker']['name']}:{atk_nm}]", p_atk)] + extras
    table.sort(key=lambda t: depth_key(t[1]))
    print("\n=== 纵深排序(最靠近球门线在前;等效距离折算到进攻队员深度)===")
    dist_atk = np.linalg.norm(p_atk - vp)
    ang_def = np.arctan(depth_slope(vp, p_def))
    field_sign = np.sign(ang_def - ang_goal)  # 场内一侧的角度符号
    for nm, p in table:
        ang_p = np.arctan(depth_slope(vp, np.asarray(p, float)))
        m_eq = abs(ang_p - ang_def) * dist_atk * (1 if depth_key(p) < depth_key(p_def) else -1)
        note = "(球门线之外)" if np.sign(ang_p - ang_goal) == -field_sign and abs(ang_p - ang_goal) > 1e-4 else ""
        print(f"  {nm:32s} 相对防守队员越位线 {m_eq:+7.1f}px {note}")

    # 4. 蒙特卡洛
    rng = np.random.default_rng(seed)
    sig_pl = cfg.get("sigma_player_px", 2.5)
    margins, n_bad = [], 0
    for _ in range(mc_iters):
        boot = []
        for f in solve_set:
            pts = f["pts"]
            idx = rng.integers(0, len(pts), len(pts))
            bf = robust_fit(pts[idx] + rng.normal(0, 0.3, (len(pts), 2)), iters=1)
            if bf is not None:
                boot.append(bf)
        if len(boot) < 2:
            n_bad += 1
            continue
        v2, _ = solve_vp(boot)
        xs = [p[0] for _, p in table]
        if v2 is None or (min(xs) - 200 < v2[0] < max(xs) + 200):
            n_bad += 1          # VP 落入点云内部,几何退化,弃用该次抽样
            continue
        d2 = p_def + rng.normal(0, sig_pl, 2)
        a2 = p_atk + rng.normal(0, sig_pl, 2)
        margins.append(signed_margin_px(v2, d2, a2, p_goal))
    margins = np.array(margins)
    p_off = float((margins > 0).mean()) if len(margins) else float("nan")
    q = np.percentile(margins, [5, 50, 95]) if len(margins) else [np.nan] * 3

    print(f"\n=== 判罚(进攻队员 vs 指定防守队员)===")
    if len(margins):
        if p_off >= 0.9:
            verdict, vkey = "越位 (OFFSIDE)", "off"
        elif p_off <= 0.1:
            verdict, vkey = "不越位 (ONSIDE)", "on"
        else:
            verdict, vkey = "无法定论 (TOO CLOSE)", "close"
    else:
        verdict, vkey = ("越位 (OFFSIDE)", "off") if margin > 0 else ("不越位 (ONSIDE)", "on")
    mtxt = f"{margin:+.0f}px"
    if ppm:
        mtxt += f" ≈ {margin / ppm:+.2f}m"
    print(f"  结论: {verdict}   边际(正=越位方向): {mtxt}")
    print(f"  蒙特卡洛 {len(margins)} 次有效抽样 (弃用 {n_bad}): "
          f"P(越位) = {p_off * 100:.1f}%,边际 5/50/95 分位 = "
          f"{q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} px")
    if vkey == "close":
        print("  说明: 边际小于测量不确定度。规则上与倒数第二人平齐不算越位,存疑利益归进攻方。")

    # 5. 渲染
    if out_path:
        render(img, vp, fits, p_def, p_atk, p_goal, margin, extras, cfg, out_path,
               vkey=vkey, p_off=p_off)
        print(f"\n已输出叠加图: {out_path}")
    return dict(vp=vp.tolist(), margin_px=float(margin), p_offside=p_off,
                verdict=vkey, mc_quantiles=[float(x) for x in q])


# ---------------------------------------------------------------- render

def ray_endpoints(vp, p, W, x_left=0):
    """过 VP 与 p 的直线在 [x_left, W] 的两端点(默认贯穿整个画面宽度)。"""
    m = (p[1] - vp[1]) / (p[0] - vp[0])
    y_at = lambda x: vp[1] + m * (x - vp[0])
    return (x_left, y_at(x_left)), (W - 1, y_at(W - 1))


def render(img, vp, fits, p_def, p_atk, p_goal, margin, extras, cfg, out_path,
           vkey=None, p_off=float("nan")):
    H, W = img.shape[:2]
    ov = img.copy()
    if vkey is None:
        vkey = "off" if margin > 0 else "on"

    # 越位带:防守线与进攻线之间的区域
    (ax0, ay0), (ax1, ay1) = ray_endpoints(vp, p_atk, W)
    (dx0, dy0), (dx1, dy1) = ray_endpoints(vp, p_def, W)
    band = np.array([[ax0, ay0], [ax1, ay1], [dx1, dy1], [dx0, dy0]], np.int32)
    shade = ov.copy()
    col_band = {"off": (60, 60, 230), "on": (80, 200, 80), "close": (0, 170, 250)}[vkey]
    cv2.fillPoly(shade, [band], col_band)
    ov = cv2.addWeighted(shade, 0.25, ov, 0.75, 0)

    for f in fits:  # 参照线(细绿)
        c, d = f["c"], f["d"]
        q0, q1 = c - d * 400, c + d * 400
        cv2.line(ov, tuple(np.int32(q0)), tuple(np.int32(q1)), (0, 200, 0), 1, cv2.LINE_AA)

    def draw_ray(p, color, thick):
        a, b = ray_endpoints(vp, p, W)
        cv2.line(ov, (int(a[0]), int(round(a[1]))), (int(b[0]), int(round(b[1]))),
                 color, thick, cv2.LINE_AA)

    draw_ray(p_def, (0, 0, 255), 3)        # 防守越位线:红
    draw_ray(p_atk, (255, 200, 0), 3)      # 进攻队员线:青蓝
    for nm, p in extras:
        if "球" in nm:
            draw_ray(p, (0, 230, 230), 1)
    for p, col in [(p_def, (0, 0, 255)), (p_atk, (255, 200, 0))]:
        cv2.circle(ov, tuple(np.int32(p)), 5, col, -1, cv2.LINE_AA)
        cv2.circle(ov, tuple(np.int32(p)), 5, (255, 255, 255), 1, cv2.LINE_AA)

    verdict = {"off": "OFFSIDE", "on": "ONSIDE", "close": "TOO CLOSE TO CALL"}[vkey]
    ppm = cfg.get("px_per_m_at_attacker")
    txt = f"{verdict}  {margin:+.0f}px"
    if ppm:
        txt += f" ({margin / ppm:+.2f} m)"
    if p_off == p_off:
        txt += f"  P(off)={p_off * 100:.0f}%"
    col_txt = {"off": (60, 60, 255), "on": (80, 220, 80), "close": (0, 190, 255)}[vkey]
    cv2.rectangle(ov, (20, 20), (900, 92), (30, 30, 30), -1)
    cv2.putText(ov, txt, (36, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col_txt, 3, cv2.LINE_AA)
    cv2.putText(ov, f"VP=({vp[0]:.0f},{vp[1]:.0f})  red=defender line  cyan=attacker",
                (36, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # 双脚部特写 inset
    def inset(center, zoom, size):
        x0 = int(np.clip(center[0] - size // 2, 0, W - size))
        y0 = int(np.clip(center[1] - size // 2, 0, H - size))
        return cv2.resize(ov[y0:y0 + size, x0:x0 + size], (size * zoom, size * zoom),
                          interpolation=cv2.INTER_LANCZOS4)
    s = 110
    ins_d, ins_a = inset(p_def, 3, s), inset(p_atk, 3, s)
    for ins, x_at, label in [(ins_a, 20, "attacker"), (ins_d, 40 + s * 3, "defender")]:
        y_at = H - s * 3 - 20
        cv2.rectangle(ov, (x_at - 3, y_at - 3), (x_at + s * 3 + 3, y_at + s * 3 + 3),
                      (255, 255, 255), 2)
        ov[y_at:y_at + s * 3, x_at:x_at + s * 3] = ins
        cv2.putText(ov, label, (x_at + 6, y_at + 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, ov)


# ---------------------------------------------------------------- picker

def pick_mode(cfg_path, image_path=None, mc_iters=4000, players_only=False):
    import os
    if not sys.stdin.isatty():
        sys.exit("取点模式需要交互式终端(能敲键盘回答提示)。\n"
                 "请在普通终端窗口里运行:\n"
                 f"  python var_offside.py {cfg_path} --pick"
                 + (f" --image {image_path}" if image_path else ""))
    import matplotlib
    try:
        matplotlib.use("QtAgg")
    except Exception:
        matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    base = {}
    if os.path.exists(cfg_path):
        try:
            base = json.load(open(cfg_path))
        except Exception:
            base = {}
    img_path = image_path or base.get("image") or input("图像路径: ").strip()
    img = cv2.imread(img_path)
    if img is None:
        sys.exit(f"无法读取图像 {img_path}")

    plt.ion()
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title("VAR picker | scroll=zoom  h=full view | "
                 "L-click=add  R-click=undo  Enter=done")
    fig.canvas.draw()
    fig.show()

    def on_scroll(ev):
        if ev.inaxes != ax or ev.xdata is None:
            return
        k = 1 / 1.3 if ev.button == "up" else 1.3
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(ev.xdata - (ev.xdata - x0) * k, ev.xdata + (x1 - ev.xdata) * k)
        ax.set_ylim(ev.ydata - (ev.ydata - y0) * k, ev.ydata + (y1 - ev.ydata) * k)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("scroll_event", on_scroll)

    def collect(n, color, marker):
        """逐点即时反馈的取点:左键加点,右键撤销,图像窗口内按回车/中键结束。"""
        pts, artists, done = [], [], {"f": False}

        def finish():
            done["f"] = True
            fig.canvas.stop_event_loop()

        def on_click(ev):
            if ev.inaxes != ax:
                return
            tb = getattr(fig.canvas, "toolbar", None)
            if tb is not None and getattr(tb, "mode", ""):
                print("   ⚠ 缩放/平移模式开着,这次点击没有记录——再点一次工具栏图标退出后重试")
                return
            if ev.button == 1 and ev.xdata is not None:
                pts.append([round(float(ev.xdata), 1), round(float(ev.ydata), 1)])
                a, = ax.plot(ev.xdata, ev.ydata, marker=marker, ms=8, mew=2,
                             color=color, ls="none")
                artists.append(a)
                fig.canvas.draw_idle()
                print(f"   ✓ 第 {len(pts)} 点: ({pts[-1][0]}, {pts[-1][1]})")
                if 0 < n <= len(pts):
                    finish()
            elif ev.button == 3 and pts:
                pts.pop()
                artists.pop().remove()
                fig.canvas.draw_idle()
                print(f"   ✗ 已撤销,当前 {len(pts)} 点")
            elif ev.button == 2:
                finish()

        def on_key(ev):
            if ev.key in ("enter", "return", "escape"):
                finish()

        cids = [fig.canvas.mpl_connect("button_press_event", on_click),
                fig.canvas.mpl_connect("key_press_event", on_key),
                fig.canvas.mpl_connect("close_event", lambda ev: finish())]
        fig.canvas.start_event_loop(timeout=0)
        for c in cids:
            fig.canvas.mpl_disconnect(c)
        return pts, artists

    def clicks(prompt, n=-1, color="r", marker="o", need=0, allow_empty=False):
        want = max(need, 0 if n < 0 else n)
        while True:
            print(prompt + "  (左键取点,右键撤销;取完在图像窗口内按回车结束)")
            pts, artists = collect(n, color, marker)
            if not pts and allow_empty:
                return []
            if len(pts) >= want:
                break
            for a in artists:
                a.remove()
            fig.canvas.draw_idle()
            print(f"   需要至少 {want} 个点,重来。")
        if len(pts) >= 2:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, lw=1.2, color=color, alpha=0.7)
            fig.canvas.draw_idle()
        return pts

    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    def auto_feature(pts):
        """采样点击处的像素颜色,自动判断黄漆线还是白线/白门框。"""
        yel = tot = 0
        for x, y in pts:
            xi, yi = int(round(x)), int(round(y))
            patch = hsv_img[max(0, yi - 3):yi + 4, max(0, xi - 3):xi + 4].reshape(-1, 3)
            h, s, v = patch[:, 0].astype(int), patch[:, 1].astype(int), patch[:, 2].astype(int)
            yel += int(((h > 12) & (h < 42) & (s > 55) & (v > 90)).sum())
            tot += len(patch)
        return "yellow" if yel > tot * 0.15 else "white"

    if players_only:
        if not base.get("parallel_lines"):
            sys.exit(f"{cfg_path} 里没有参照线,无法只更新球员点。先跑一次完整 --pick。")
        cfg = base
        image_changed = base.get("image") != img_path
        cfg["image"] = img_path
        print("\n== 复用已有参照线,只更新球员/参考点 ==")
        print("   前提:此帧与标定帧机位姿态相同(未转动未变焦)!")
        if image_changed:
            print("\n== 图片已更换,重新确认球门线参考点 ==")
            cfg["goal_ref"] = clicks("在真实球门线上任取 1 点(用于确定哪一侧是球门方向)",
                                     n=1, color="yellow", need=1)[0]
    else:
        cfg = {"image": img_path, "parallel_lines": []}
    if not players_only:
        print("\n== 第 1 步:平行参照线(与真实球门线 3D 平行的线,至少 2 条,越多越稳)==")
        print("   可选:球门线本身、大禁区前沿线、真门横梁、中线、对面球门线。")
        print("   切勿使用:备用球门、其他场地的线、跑道/装饰线!颜色自动识别。")
        while True:
            k = len(cfg["parallel_lines"]) + 1
            pts = clicks(f"参照线 {k}:沿线取 ≥2 点、均匀分散避开遮挡;不取点直接回车=画完了",
                         color="lime", need=2, allow_empty=True)
            if not pts:
                if len(cfg["parallel_lines"]) >= 2:
                    break
                print("   至少要 2 条,请继续。")
                continue
            feat = auto_feature(pts)
            print(f"   颜色自动识别: {'黄漆' if feat == 'yellow' else '白色'}")
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            axis = "h" if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else "v"
            cfg["parallel_lines"].append(
                {"name": f"参照线{k}", "feature": feat, "axis": axis,
                 "anchors": pts, "win": 6, "barw": 4, "minc": 4.0})

        print("\n== 第 2 步:球门线参考点 ==")
        cfg["goal_ref"] = clicks("在真实球门线上任取 1 点(用于确定哪一侧是球门方向)",
                                 n=1, color="yellow", need=1)[0]

    print("\n== 第 3 步:防守队员(判罚基准)==")
    dpts = clicks("点选其可能最靠近球门线的身体触地点(脚跟+脚尖都点,程序自动取最靠前)",
                  color="red", marker="x", need=1)
    cfg["defender"] = {"name": "倒数第二名防守人", "candidates":
                       [{"name": f"点{k + 1}", "pt": p} for k, p in enumerate(dpts)]}

    print("\n== 第 4 步:进攻队员 ==")
    apts = clicks("点选其最靠近球门线的触地部位(如前脚鞋尖;可多点)", color="cyan",
                  marker="x", need=1)
    cfg["attacker"] = {"name": "进攻队员", "candidates":
                       [{"name": f"点{k + 1}", "pt": p} for k, p in enumerate(apts)]}

    print("\n== 第 5 步:其他参考点(球、守门员、其他防守人……可选但强烈建议标上球)==")
    extras = []
    while True:
        nm = input("参考点名称(空=结束): ").strip()
        if not nm:
            break
        p = clicks(f"   点选『{nm}』", n=1, color="orange", marker="+", need=1)
        extras.append({"name": nm, "pt": p[0]})
    cfg["extra_points"] = extras

    old = cfg.get("px_per_m_at_attacker")
    s = input(f"\n比例:进攻队员位置每米约多少像素(身高像素/1.75 估算;"
              f"空={'沿用 %.0f' % old if old else '只报像素'}): ").strip()
    if s:
        cfg["px_per_m_at_attacker"] = float(s)
    cfg["sigma_player_px"] = cfg.get("sigma_player_px", 2.5)

    json.dump(cfg, open(cfg_path, "w"), ensure_ascii=False, indent=2)
    print(f"\n配置已写入 {cfg_path}(线名/球员名可在文件里改)")
    plt.ioff()
    plt.close(fig)
    out = os.path.splitext(cfg["image"])[0] + "_overlay.png"   # 结果输出到图片同目录
    run(cfg, mc_iters, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--mc", type=int, default=4000)
    ap.add_argument("--out", default="var_overlay.png")
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--pick-players", action="store_true",
                    help="复用配置里的参照线,只重新点选球员/参考点(要求机位姿态与标定帧相同)")
    ap.add_argument("--image", help="取点模式下指定新图像路径")
    args = ap.parse_args()
    if args.pick or args.pick_players:
        pick_mode(args.config, args.image, args.mc, players_only=args.pick_players)
    else:
        run(json.load(open(args.config)), args.mc, args.out)
