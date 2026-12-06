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

from auto_lines import choose_family, detect_specs, families, midfield_candidates, paint_masks
from geometry import cross, ray_error, segment, solve_vp, usable_vp, validate_geometry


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
    if len(keep) < 8 or not np.isfinite(keep).all() or not np.any(np.ptp(keep, axis=0)):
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

def depth_angle(vp, p, goal):
    direction = goal - vp
    delta = p - vp
    return np.arctan2(cross(direction, delta), direction @ delta)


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
    masks = paint_masks(hsv)
    colored = {name: cv2.GaussianBlur(np.where(masks[name], sat * val / 255, 0), (3, 3), 0)
               for name in ("red", "blue")}
    return {"white": white, "yellow": yellow, **colored,
            "gray": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)}


def fit_reference(feats, spec, scale):
    pts = trace_ridge(feats[spec.get("feature", "white")], spec["anchors"],
                      axis=spec.get("axis", "h"), win=spec.get("win", 5),
                      barw=spec.get("barw", 4), minc=spec.get("minc", 5.0),
                      ranges=spec.get("ranges"))
    f = robust_fit(pts, tol=scale / 1600)
    if f is not None:
        along = (pts - f["c"]) @ f["d"]
        residuals = pts @ f["line"][:2] + f["line"][2]
        bins = np.array_split(residuals[np.argsort(along)], min(8, len(pts) // 4))
        f.update(name=spec["name"], check_only=spec.get("check_only", False),
                 marking_id=spec.get("marking_id"),
                 bend=max(abs(np.median(b)) for b in bins),
                 role="holdout" if spec.get("check_only") else "fit",
                 feature=spec.get("feature", "white"))
    return f


def sample_margins(solve_set, vp, p_def, p_atk, p_goal, shape, count, sig_pl, seed):
    rng = np.random.default_rng(seed)
    scale = np.hypot(*shape[:2])
    margins = []
    for _ in range(count):
        boot = []
        for f in solve_set:
            pts = f["pts"]
            idx = rng.integers(0, len(pts), len(pts))
            bf = robust_fit(pts[idx] + rng.normal(0, 0.0002 * scale, pts.shape), iters=1)
            if bf is not None:
                boot.append(bf)
        if len(boot) != len(solve_set):
            continue
        v2, _ = solve_vp(boot)
        d2 = p_def + rng.normal(0, sig_pl, 2)
        a2 = p_atk + rng.normal(0, sig_pl, 2)
        points = (d2, a2, p_goal)
        if (not usable_vp(v2, points, shape)
                or any((p_goal - v2) @ (p - v2) <= 0 for p in (d2, a2))
                or any(ray_error(v2, p, p + (p - vp) / np.linalg.norm(p - vp)
                                 * (0.085 * scale)) > 0.005 * scale for p in points)):
            continue
        margins.append(signed_margin_px(v2, d2, a2, p_goal))
    return np.asarray(margins)


def classify(geometry_status, margins):
    if geometry_status != "verified":
        return geometry_status, None
    if not len(margins):
        return "no_samples", None
    p_off = float((margins > 0).mean())
    return ("off" if p_off >= 0.9 else "on" if p_off <= 0.1 else "close"), p_off


def run(cfg, mc_iters, out_path, seed=7):
    img = cv2.imread(cfg["image"])
    if img is None:
        sys.exit(f"无法读取图像 {cfg['image']}")
    feats = build_features(img)
    scale = np.hypot(*img.shape[:2])
    fits = []
    failed_holdouts = []
    for spec in cfg["parallel_lines"]:
        f = fit_reference(feats, spec, scale)
        if f is None:
            print(f"  {spec['name']}: 追踪失败")
            if spec.get("check_only"):
                failed_holdouts.append(spec["name"])
        else:
            fits.append(f)
    candidates = [np.array(c["pt"], float) for role in ("defender", "attacker")
                  for c in cfg[role]["candidates"]]
    p_goal = np.array(cfg["goal_ref"], float)
    geom = validate_geometry(fits, candidates + [p_goal], img.shape)
    if failed_holdouts:
        geom.status, geom.reason, geom.vp = "failed", "Untraceable holdout", None
    vp = geom.vp
    print("=== 参照线拟合 ===")
    for i, f in enumerate(fits, 1):
        print(f"  {i}. {f['name']}: n={len(f['pts'])}, rms={f['rms']:.2f}px [{f['role']}]")
    for name in dict.fromkeys(name for name, _, _ in geom.checks):
        checks = [(error, drift) for n, error, drift in geom.checks if n == name]
        print(f"  留出 {name}: 最大可见段偏差 {max(e for e, _ in checks):.2f}px / "
              f"球员附近最大漂移 {max(d for _, d in checks):.2f}px")

    if vp is not None and any((p_goal - vp) @ (p - vp) <= 0 for p in candidates):
        geom.status, geom.reason, vp = "failed", "Players straddle VP relative to goal", None
    margin, q, pts = None, [], None
    extras = [(e["name"], np.array(e["pt"], float)) for e in cfg.get("extra_points", [])]
    margins = np.array([])
    if vp is not None:
        def best(role):
            return np.array(min(cfg[role]["candidates"],
                                key=lambda c: abs(depth_angle(vp, c["pt"], p_goal)))["pt"], float)
        p_def, p_atk = best("defender"), best("attacker")
        if ray_error(vp, p_def, p_goal) < 0.002 * scale:
            geom.status, geom.reason = "unverified", "Ambiguous goal direction"
        else:
            margin = signed_margin_px(vp, p_def, p_atk, p_goal)
            pts = (p_def, p_atk)
        if geom.status == "verified":
            margins = sample_margins(geom.solve_set, vp, p_def, p_atk, p_goal, img.shape,
                                     mc_iters, cfg.get("sigma_player_px", 2.5), seed)
    verdict, p_off = classify(geom.status, margins)
    labels = {"verified": "参考几何已验证", "failed": "校验失败／无法划线",
              "unverified": "方向未验证", "no_samples": "无有效抽样",
              "close": "无法定论（太接近）", "on": "不越位", "off": "越位"}
    print(f"几何: {labels[geom.status]} ({geom.reason})")
    print(f"结论: {labels[verdict]}")
    if margin is not None and verdict in ("off", "on", "close"):
        ppm = cfg.get("px_per_m_at_attacker")
        suffix = f"（按配置比例粗略换算 {margin / ppm:+.2f} m，非精度）" if ppm else ""
        print(f"  图像边际（正=进攻方向）: {margin:+.1f}px{suffix}")
    if len(margins):
        q = np.percentile(margins, [5, 50, 95]).tolist()
        print(f"蒙特卡洛: 有效 {len(margins)}/{mc_iters}, P(越位)={p_off:.1%}, "
              f"边际 5/50/95 分位={q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}px")
    if out_path:
        reason = "No valid Monte Carlo samples" if verdict == "no_samples" else geom.reason
        if not cv2.imwrite(out_path, render(img, vp, fits, pts, extras, verdict, reason, margin, p_off)):
            raise OSError(f"无法写入叠加图 {out_path}")
        print(f"已输出叠加图: {out_path}")
    return dict(vp=vp.tolist() if vp is not None else None, geometry=geom.status,
                reason=geom.reason, checks=geom.checks, margin_px=margin, p_offside=p_off,
                verdict=verdict, mc_quantiles=q, mc_valid=len(margins))


# ---------------------------------------------------------------- render

def render(img, vp, fits, pts, extras, verdict, reason, margin, p_off):
    h, w = img.shape[:2]
    ov = img.copy()
    colors = {"fit": (60, 210, 90), "holdout": (230, 180, 30),
              "duplicate": (150, 150, 150), "rejected": (30, 90, 250)}
    for i, f in enumerate(fits, 1):
        color = colors[f["role"]]
        along = (f["pts"] - f["c"]) @ f["d"]
        # Draw only observed spans, not bridges through an occlusion.
        coords = np.sort(along)
        gaps = np.flatnonzero(np.diff(coords) > max(3, 0.004 * np.hypot(w, h)))
        for span in np.split(coords, gaps + 1):
            a, b = np.rint(f["c"] + np.array([span[0], span[-1]])[:, None] * f["d"]).astype(int)
            cv2.line(ov, tuple(a), tuple(b), color, 2, cv2.LINE_AA)
        cv2.putText(ov, str(i), tuple(np.rint(f["c"]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    def draw_ray(p, color, thickness):
        d = p - vp
        length = np.linalg.norm(d)
        if not length:
            return
        d *= 2 * np.hypot(w, h) / length
        a, b = np.rint([p - d, p + d]).astype(int)
        ok, a, b = cv2.clipLine((0, 0, w, h), tuple(a), tuple(b))
        if ok:
            cv2.line(ov, a, b, color, thickness, cv2.LINE_AA)

    if vp is not None and pts is not None:
        trial = verdict in ("unverified", "no_samples")
        for p, color in zip(pts, ((0, 0, 255), (255, 200, 0))):
            color = (170, 170, 170) if trial else color
            draw_ray(p, color, 1 if trial else 3)
            cv2.circle(ov, tuple(np.rint(p).astype(int)), 5, color, -1, cv2.LINE_AA)
        for name, p in extras:
            if "球" in name:
                draw_ray(p, (0, 230, 230), 1)
    labels = {"off": "OFFSIDE", "on": "ONSIDE", "close": "TOO CLOSE TO CALL",
              "failed": "GEOMETRY FAILED", "unverified": "UNVERIFIED (TRIAL ONLY)",
              "no_samples": "NO VALID SAMPLES (TRIAL ONLY)"}
    title = labels[verdict]
    if p_off is not None:
        title += f" | {margin:+.1f}px | P(off)={p_off:.0%}"
    for i, f in enumerate(fits, 1):
        if reason.endswith(": " + f["name"]):
            reason = reason.removesuffix(f["name"]) + f"marking #{i}"
            break
    text = [title, reason, "Green: fit/leave-one-out   Blue: holdout   Gray: duplicate/trial"]
    cv2.rectangle(ov, (0, 0), (w - 1, 76), (30, 30, 30), -1)
    for i, line in enumerate(text):
        line = line.encode("ascii", "replace").decode()
        width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]
        cv2.putText(ov, line, (8, 21 + 23 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    min(0.65, (w - 16) / max(1, width)), (230, 230, 230), 1, cv2.LINE_AA)
    return ov


# ---------------------------------------------------------------- picker

def pick_mode(cfg_path, image_path=None, mc_iters=4000, players_only=False, auto=False, out_path=None):
    import os
    if not sys.stdin.isatty():
        sys.exit("取点模式需要交互式终端(能敲键盘回答提示)。\n"
                 "请在普通终端窗口里运行:\n"
                 f"  python var_offside.py {cfg_path} " + ("--pick-auto" if auto else "--pick")
                 + (f" --image {image_path}" if image_path else ""))
    import matplotlib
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
            if not plt.fignum_exists(fig.number):
                sys.exit("已取消取点，未写入配置。")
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
        image_changed = os.path.realpath(base["image"]) != os.path.realpath(img_path)
        cfg["image"] = img_path
        print("\n== 复用已有参照线,只更新球员/参考点 ==")
        print("   前提:此帧与标定帧机位姿态相同(未转动未变焦)!")
        if image_changed:
            sys.exit("新图像不能复用旧像素参照线。请改用 --pick-auto 或 --pick。")
    else:
        cfg = {"image": img_path, "parallel_lines": []}
    if auto:
        specs = detect_specs(img, fit_reference, build_features)
        features = build_features(img)
        scale = np.hypot(*img.shape[:2])
        candidates = [(spec, f) for spec in specs
                      if (f := fit_reference(features, spec, scale)) is not None]
        fits = [f for _, f in candidates]
        groups = families(fits, img.shape)
        midfield = midfield_candidates(img, fits) if groups else set()
        group = choose_family(fits, groups, img.shape, midfield=midfield)
        if group is None and any(len(g) >= 3 for g in groups):
            artists = []
            for f in fits:
                a, b = segment(f)
                artists += ax.plot(*zip(a, b), color="cyan", lw=1, alpha=0.55)
            fig.canvas.draw_idle()
            confirmed = clicks("点一下当前比赛场地的中线；中线不在画面时点球门线或禁区前沿。"
                               "回车跳过并手画", n=1, allow_empty=True)
            group = choose_family(fits, groups, img.shape, np.array(confirmed[0])) if confirmed else None
            for artist in artists:
                artist.remove()
        if group is None:
            print("自动找线未取得三条可独立校验的同族标线，或场地方向仍有歧义。切换手动模式。")
            auto = False
        else:
            holdout = next((i for i in reversed(group) if i not in midfield), group[-1])
            for i in group:
                spec, f = candidates[i]
                spec["check_only"] = (i == holdout)
                cfg["parallel_lines"].append(spec)
                a, b = segment(f)
                ax.plot(*zip(a, b), color="deepskyblue" if spec["check_only"] else "lime", lw=2)
            fig.canvas.draw_idle()
            print("自动参考线（绿：拟合，蓝：独立留出）：" +
                  "、".join(spec["name"] for spec in cfg["parallel_lines"]))
    if not players_only and not auto:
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

    if not players_only:
        print("\n== 第 2 步:球门线参考点 ==")
        cfg["goal_ref"] = clicks("在进攻目标球门线上点 1 点；若球门线出画，就在球员前方、靠目标球门侧的草地上点 1 点",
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
    elif old:
        cfg["px_per_m_at_attacker"] = old
    cfg["sigma_player_px"] = cfg.get("sigma_player_px", 2.5)

    json.dump(cfg, open(cfg_path, "w"), ensure_ascii=False, indent=2)
    print(f"\n配置已写入 {cfg_path}(线名/球员名可在文件里改)")
    plt.ioff()
    plt.close(fig)
    out = out_path or os.path.splitext(cfg["image"])[0] + "_overlay.png"   # 结果输出到图片同目录
    run(cfg, mc_iters, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--mc", type=int, default=4000)
    ap.add_argument("--out")
    picker = ap.add_mutually_exclusive_group()
    picker.add_argument("--pick", action="store_true")
    picker.add_argument("--pick-auto", action="store_true",
                        help="在当前关键帧找球场标线，必要时确认线族，再手动点选球员")
    picker.add_argument("--pick-players", action="store_true",
                    help="仅在同一张图像上复用已有参照线，重新点选球员/参考点")
    ap.add_argument("--image", help="取点模式下指定新图像路径")
    args = ap.parse_args()
    if args.mc < 0:
        ap.error("--mc must be nonnegative")
    if args.pick or args.pick_players or args.pick_auto:
        pick_mode(args.config, args.image, args.mc, players_only=args.pick_players,
                  auto=args.pick_auto, out_path=args.out)
    else:
        with open(args.config) as config:
            run(json.load(config), args.mc, args.out or "var_overlay.png")
