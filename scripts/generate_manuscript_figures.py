import os
import re
import ast
import math
import json
import shutil
import hashlib
import argparse
import tempfile
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FixedLocator, FixedFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image


# ==============================================================================
# 0. CONFIGURATION, PATH DETECTION, AND JOURNAL TYPOGRAPHY
# ==============================================================================
BACKUP_STAMP = "2026_12_01"
BACKUP_FOLDER_NAME = f"00_legacy_figures_backup_{BACKUP_STAMP}"
FINAL_FOLDER_NAME = "08_manuscript_figures_final"

PROJECT_ROOT = Path(os.environ.get("N1_PROJECT_ROOT", os.path.expanduser("~/Desktop/n1_project"))).resolve()
SCRIPT_DIR = Path(__file__).resolve().parent
PYMOL_S2_S3_SCRIPT = SCRIPT_DIR / "render_figs_s2_s3_pymol.py"

RESULTS_MAC = PROJECT_ROOT / "05_results"
FINAL_DIR_MAC = RESULTS_MAC / FINAL_FOLDER_NAME
STAGING_DIR = FINAL_DIR_MAC / "_pymol_staging"

FIGURE_EXTS = {".png", ".jpg", ".jpeg", ".pdf", ".svg"}

# Preserve raw source panel folders in place (copy to backup, never move out)
PRESERVE_SOURCE_DIR_NAMES = {
    "day9_pub_panels_clean",
    "day9_pub_panels_labeled",
    "pastml_web_svgs",
    "pastml_web_outputs",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_google_drive_project_root() -> Path:
    env_override = os.environ.get("N1_DRIVE_ROOT")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"N1_DRIVE_ROOT does not exist: {p}")

    candidates = []
    cloud_storage = Path.home() / "Library" / "CloudStorage"
    if cloud_storage.is_dir():
        for gd in sorted(cloud_storage.glob("GoogleDrive-*")):
            for sub in ("My Drive/n1_project", "MyDrive/n1_project"):
                p = gd / sub
                if p.is_dir():
                    candidates.append(p)

    legacy_gd = Path.home() / "Google Drive" / "My Drive" / "n1_project"
    if legacy_gd.is_dir():
        candidates.append(legacy_gd)

    if not candidates:
        raise FileNotFoundError(
            "Could not find mounted Google Drive for Desktop n1_project folder under "
            "~/Library/CloudStorage/GoogleDrive-*/My Drive/n1_project. "
            "Ensure Google Drive for Desktop is running or export N1_DRIVE_ROOT=/path/to/n1_project."
        )
    if len(candidates) > 1:
        print("[WARN] Multiple Google Drive n1_project mounts found; selecting first:", candidates[0])
    return candidates[0].resolve()


def save_fig_all_formats(fig, stem: str, dpi: int = 600):
    FINAL_DIR_MAC.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        out_path = FINAL_DIR_MAC / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.20)
        print(f"  Saved -> {out_path}")
    plt.close(fig)


# ==============================================================================
# 1. LEGACY FIGURE ARCHIVE WITH DRY-RUN SUPPORT (MAC + GOOGLE DRIVE)
# ==============================================================================
def archive_legacy_figures(project_root: Path, label: str, dry_run: bool = False):
    results_dir = project_root / "05_results"
    if not results_dir.is_dir():
        raise FileNotFoundError(f"[{label}] Missing 05_results directory: {results_dir}")

    backup_root = results_dir / BACKUP_FOLDER_NAME
    if not dry_run:
        backup_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    moved_count = 0
    copied_count = 0

    for dirpath, dirnames, filenames in os.walk(results_dir):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(results_dir)
        top_part = rel_dir.parts[0] if rel_dir.parts else ""

        if top_part.startswith("00_legacy_figures_backup_") or top_part == FINAL_FOLDER_NAME:
            dirnames[:] = []
            continue

        preserve_in_place = any(part in PRESERVE_SOURCE_DIR_NAMES for part in rel_dir.parts)

        for fname in sorted(filenames):
            src = cur / fname
            if src.suffix.lower() not in FIGURE_EXTS:
                continue

            rel_file = src.relative_to(results_dir)
            dst = backup_root / rel_file
            if dst.exists():
                continue

            action = "copy_preserved_asset" if preserve_in_place else "move_legacy_figure"
            if dry_run:
                print(f"  [DRY-RUN {label}] {action}: 05_results/{rel_file} -> 05_results/{BACKUP_FOLDER_NAME}/{rel_file}")
                if preserve_in_place:
                    copied_count += 1
                else:
                    moved_count += 1
                continue

            dst.parent.mkdir(parents=True, exist_ok=True)
            digest = sha256_file(src)
            size_bytes = src.stat().st_size

            if preserve_in_place:
                shutil.copy2(src, dst)
                copied_count += 1
            else:
                shutil.move(str(src), str(dst))
                moved_count += 1

            manifest_rows.append({
                "location": label,
                "action": action,
                "original_relpath": str(Path("05_results") / rel_file),
                "archive_relpath": str(Path("05_results") / BACKUP_FOLDER_NAME / rel_file),
                "bytes": size_bytes,
                "sha256": digest,
            })

    if dry_run:
        print(
            f"[DRY-RUN {label}] Would move {moved_count} legacy figures and copy {copied_count} preserved assets "
            f"into {backup_root}"
        )
        return

    manifest_path = backup_root / "legacy_archive_manifest.csv"
    if manifest_path.exists() and manifest_rows:
        prev = pd.read_csv(manifest_path)
        pd.concat([prev, pd.DataFrame(manifest_rows)], ignore_index=True).to_csv(manifest_path, index=False)
    elif manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    elif not manifest_path.exists():
        pd.DataFrame(columns=["location", "action", "original_relpath", "archive_relpath", "bytes", "sha256"]).to_csv(
            manifest_path, index=False
        )

    print(
        f"[ARCHIVE {label}] Moved {moved_count} legacy figures, copied {copied_count} preserved assets "
        f"-> {backup_root} (manifest: {manifest_path.name})"
    )


# ==============================================================================
# 2. TRANSFORM-AWARE SVG PATCHER WITH PIXEL-VERIFIED UNCLIPPED RASTERIZATION
# ==============================================================================
def find_pastml_svg(filename: str) -> Path:
    base = RESULTS_MAC / "part5b_phylo_asr"
    direct_paths = [
        base / "full" / "pastml_web_svgs" / filename,
        base / "full" / "pastml_web_outputs" / filename,
        base / "pastml_web_svgs" / filename,
        base / "pastml_web_outputs" / filename,
    ]
    for p in direct_paths:
        if p.is_file():
            return p
    hits = list(base.rglob(filename))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Could not locate PastML SVG {filename} under {base}")


def _svg_tag(el) -> str:
    return el.tag.split("}")[-1].lower() if isinstance(el.tag, str) else ""


def _parse_float(val, default=0.0) -> float:
    if val is None:
        return default
    m = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(val))
    return float(m.group(0)) if m else default


def _parse_svg_transform(t_str: str) -> np.ndarray:
    M = np.eye(3, dtype=float)
    if not t_str:
        return M
    for name, args_str in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", t_str):
        nums = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", args_str)]
        op = name.lower()
        T = np.eye(3, dtype=float)
        if op == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            T = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
        elif op == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            T = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]])
        elif op == "rotate" and len(nums) >= 1:
            ang = math.radians(nums[0])
            c, s = math.cos(ang), math.sin(ang)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                T1 = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
                T2 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
                T = T1 @ R @ T2
            else:
                T = R
        elif op == "matrix" and len(nums) == 6:
            a, b, c, d, e, f = nums
            T = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]])
        M = M @ T
    return M


def _extract_path_points(d_str: str) -> list:
    if not d_str:
        return []
    num_re = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
    flag_re = re.compile(r"[01]")
    cmd_re = re.compile(r"[A-Za-z]")
    sep_re = re.compile(r"[\s,]+")

    pos, n = 0, len(d_str)
    pts = []
    cx, cy, sx, sy = 0.0, 0.0, 0.0, 0.0
    cmd = None

    def skip_sep():
        nonlocal pos
        m = sep_re.match(d_str, pos)
        if m:
            pos = m.end()

    def read_num():
        nonlocal pos
        skip_sep()
        m = num_re.match(d_str, pos)
        if not m:
            return None
        pos = m.end()
        return float(m.group(0))

    def read_flag():
        nonlocal pos
        skip_sep()
        m = flag_re.match(d_str, pos)
        if not m:
            return None
        pos = m.end()
        return int(m.group(0))

    while pos < n:
        skip_sep()
        if pos >= n:
            break
        m_cmd = cmd_re.match(d_str, pos)
        if m_cmd:
            cmd = m_cmd.group(0)
            pos = m_cmd.end()
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
                pts.append((cx, cy))
                continue
        if cmd is None:
            pos += 1
            continue

        if cmd in ("M", "m", "L", "l", "T", "t"):
            x, y = read_num(), read_num()
            if x is None or y is None:
                break
            cx, cy = (cx + x, cy + y) if cmd.islower() else (x, y)
            if cmd in ("M", "m"):
                sx, sy = cx, cy
                cmd = "l" if cmd == "m" else "L"
            pts.append((cx, cy))
        elif cmd in ("H", "h"):
            x = read_num()
            if x is None:
                break
            cx = cx + x if cmd == "h" else x
            pts.append((cx, cy))
        elif cmd in ("V", "v"):
            y = read_num()
            if y is None:
                break
            cy = cy + y if cmd == "v" else y
            pts.append((cx, cy))
        elif cmd in ("C", "c"):
            vals = [read_num() for _ in range(6)]
            if any(v is None for v in vals):
                break
            x1, y1, x2, y2, x, y = vals
            if cmd == "c":
                pts.extend([(cx + x1, cy + y1), (cx + x2, cy + y2), (cx + x, cy + y)])
                cx, cy = cx + x, cy + y
            else:
                pts.extend([(x1, y1), (x2, y2), (x, y)])
                cx, cy = x, y
        elif cmd in ("S", "s", "Q", "q"):
            vals = [read_num() for _ in range(4)]
            if any(v is None for v in vals):
                break
            x1, y1, x, y = vals
            if cmd.islower():
                pts.extend([(cx + x1, cy + y1), (cx + x, cy + y)])
                cx, cy = cx + x, cy + y
            else:
                pts.extend([(x1, y1), (x, y)])
                cx, cy = x, y
        elif cmd in ("A", "a"):
            rx = read_num()
            ry = read_num()
            _rot = read_num()
            _fa = read_flag()
            _fs = read_flag()
            x = read_num()
            y = read_num()
            if any(v is None for v in (rx, ry, _rot, _fa, _fs, x, y)):
                break
            rx, ry = abs(rx), abs(ry)
            nx, ny = (cx + x, cy + y) if cmd == "a" else (x, y)
            pts.extend([
                (cx, cy), (nx, ny),
                ((cx + nx) / 2.0 - rx, (cy + ny) / 2.0 - ry),
                ((cx + nx) / 2.0 + rx, (cy + ny) / 2.0 + ry),
            ])
            cx, cy = nx, ny
        else:
            pos += 1
    return pts


def _extract_font_size(el, inherited_fs: float) -> float:
    fs_attr = el.attrib.get("font-size")
    if fs_attr:
        return _parse_float(fs_attr, inherited_fs)
    style = el.attrib.get("style", "")
    m = re.search(r"font-size\s*:\s*([0-9.]+)", style)
    if m:
        return float(m.group(1))
    return inherited_fs


def _compute_svg_geometry_bbox(root):
    all_pts = []
    circle_count = 0
    labels = []

    def add_pts(local_pts, M):
        if not local_pts:
            return
        arr = np.array([[p[0], p[1], 1.0] for p in local_pts], dtype=float).T
        out = (M @ arr)[:2, :].T
        for x, y in out:
            if np.isfinite(x) and np.isfinite(y):
                all_pts.append((float(x), float(y)))

    def walk(el, M, inherited_fs=14.0):
        nonlocal circle_count
        tag = _svg_tag(el)
        if tag in ("defs", "clippath", "mask", "style", "metadata", "title", "desc"):
            return
        disp = el.attrib.get("display", "").strip().lower()
        vis = el.attrib.get("visibility", "").strip().lower()
        if disp == "none" or vis == "hidden":
            return

        M_cur = M @ _parse_svg_transform(el.attrib.get("transform", ""))
        fs = _extract_font_size(el, inherited_fs)

        if tag == "circle":
            cx = _parse_float(el.attrib.get("cx"), 0.0)
            cy = _parse_float(el.attrib.get("cy"), 0.0)
            r = _parse_float(el.attrib.get("r"), 0.0)
            sw = _parse_float(el.attrib.get("stroke-width"), 2.0) * 0.5
            rr = r + sw
            if r > 0:
                circle_count += 1
                add_pts([(cx - rr, cy - rr), (cx + rr, cy + rr), (cx - rr, cy + rr), (cx + rr, cy - rr)], M_cur)
        elif tag == "ellipse":
            cx = _parse_float(el.attrib.get("cx"), 0.0)
            cy = _parse_float(el.attrib.get("cy"), 0.0)
            rx = _parse_float(el.attrib.get("rx"), 0.0)
            ry = _parse_float(el.attrib.get("ry"), 0.0)
            if rx > 0 or ry > 0:
                circle_count += 1
                add_pts([(cx - rx, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry), (cx + rx, cy - ry)], M_cur)
        elif tag == "rect":
            w_raw = str(el.attrib.get("width", ""))
            h_raw = str(el.attrib.get("height", ""))
            fill = el.attrib.get("fill", "").strip().lower()
            is_bg = ("%" in w_raw or "%" in h_raw or fill in ("white", "#fff", "#ffffff", "rgb(255,255,255)"))
            if not is_bg:
                x = _parse_float(el.attrib.get("x"), 0.0)
                y = _parse_float(el.attrib.get("y"), 0.0)
                w = _parse_float(w_raw, 0.0)
                h = _parse_float(h_raw, 0.0)
                if w > 0 and h > 0:
                    add_pts([(x, y), (x + w, y), (x, y + h), (x + w, y + h)], M_cur)
        elif tag == "line":
            x1, y1 = _parse_float(el.attrib.get("x1")), _parse_float(el.attrib.get("y1"))
            x2, y2 = _parse_float(el.attrib.get("x2")), _parse_float(el.attrib.get("y2"))
            add_pts([(x1, y1), (x2, y2)], M_cur)
        elif tag in ("polygon", "polyline"):
            nums = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", el.attrib.get("points", ""))]
            pts = [(nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]
            add_pts(pts, M_cur)
        elif tag == "path":
            pts = _extract_path_points(el.attrib.get("d", ""))
            add_pts(pts, M_cur)
        elif tag == "text":
            txt = "".join(el.itertext()).strip()
            if txt:
                labels.append(txt)
                x = _parse_float(el.attrib.get("x"), 0.0)
                y = _parse_float(el.attrib.get("y"), 0.0)
                est_w = max(fs, 0.78 * fs * len(txt))
                anchor = el.attrib.get("text-anchor", "").strip().lower()
                if not anchor:
                    m_a = re.search(r"text-anchor\s*:\s*([a-z]+)", el.attrib.get("style", ""))
                    anchor = m_a.group(1) if m_a else "middle"
                if anchor == "start":
                    x0, x1 = x, x + est_w
                elif anchor == "end":
                    x0, x1 = x - est_w, x
                else:
                    x0, x1 = x - est_w * 0.60, x + est_w * 0.60
                add_pts([(x0, y - fs * 1.2), (x1, y + fs * 0.6)], M_cur)

        for child in list(el):
            walk(child, M_cur, fs)

    walk(root, np.eye(3, dtype=float))
    if not all_pts:
        return None, circle_count, labels
    arr = np.asarray(all_pts, dtype=float)
    bbox = (float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max()))
    return bbox, circle_count, labels


def _write_unclipped_svg(src_svg: Path, dst_svg: Path, box_override=None, square_pad: bool = False):
    SVG_NS = "http://www.w3.org/2000/svg"
    ET.register_namespace("", SVG_NS)
    tree = ET.parse(str(src_svg))
    root = tree.getroot()

    # Strip every clipping mask, clip-path attribute, CSS clip-path, and hidden overflow
    for parent in list(root.iter()):
        for child in list(parent):
            if _svg_tag(child) == "clippath":
                parent.remove(child)
        if "clip-path" in parent.attrib:
            del parent.attrib["clip-path"]
        if _svg_tag(parent) == "svg" or ("overflow" in parent.attrib and parent.attrib["overflow"].strip().lower() == "hidden"):
            parent.attrib["overflow"] = "visible"
        if "style" in parent.attrib:
            st = re.sub(r"clip-path\s*:[^;]+;?", "", parent.attrib["style"], flags=re.IGNORECASE)
            st = re.sub(r"overflow\s*:\s*hidden;?", "overflow:visible;", st, flags=re.IGNORECASE)
            if parent is root:
                st = re.sub(r"(?:^|;)\s*(?:width|height)\s*:[^;]+", "", st, flags=re.IGNORECASE)
            parent.attrib["style"] = st.strip(" ;")

    bbox, n_circles, labels = _compute_svg_geometry_bbox(root)

    # Also union with original root viewBox if present
    orig_vb = root.attrib.get("viewBox", "")
    vb_nums = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", orig_vb)]
    if len(vb_nums) == 4 and bbox is not None:
        ox, oy, ow, oh = vb_nums
        bbox = (min(bbox[0], ox), min(bbox[1], oy), max(bbox[2], ox + ow), max(bbox[3], oy + oh))
    elif len(vb_nums) == 4 and bbox is None:
        ox, oy, ow, oh = vb_nums
        bbox = (ox, oy, ox + ow, oy + oh)

    if box_override is not None:
        vx, vy, vw, vh = box_override
    elif bbox is not None:
        min_x, min_y, max_x, max_y = bbox
        bw = max(1.0, max_x - min_x)
        bh = max(1.0, max_y - min_y)
        pad = max(140.0, 0.16 * max(bw, bh))
        pad_r = max(450.0, 0.26 * max(bw, bh))
        vx, vy = min_x - pad, min_y - pad
        vw, vh = bw + pad + pad_r, bh + 2.0 * pad
    else:
        vx, vy, vw, vh = 0.0, 0.0, 1200.0, 900.0

    if square_pad:
        side = max(vw, vh)
        cx = vx + vw * 0.5
        cy = vy + vh * 0.5
        vx, vy, vw, vh = cx - side * 0.5, cy - side * 0.5, side, side

    # Normalize origin to (0, 0) via wrapper <g> so macOS QuickLook never clips negative origins
    wrapper = ET.Element(f"{{{SVG_NS}}}g", {"transform": f"translate({-vx:.3f}, {-vy:.3f})"})
    keep_top = {"defs", "style", "title", "desc", "metadata"}
    for child in list(root):
        if _svg_tag(child) not in keep_top:
            root.remove(child)
            wrapper.append(child)
    root.append(wrapper)

    root.attrib["viewBox"] = f"0 0 {vw:.2f} {vh:.2f}"
    root.attrib["width"] = f"{vw:.2f}"
    root.attrib["height"] = f"{vh:.2f}"
    root.attrib["preserveAspectRatio"] = "xMidYMid meet"
    root.attrib["overflow"] = "visible"

    tree.write(str(dst_svg), encoding="utf-8", xml_declaration=True)
    return (vx, vy, vw, vh), n_circles, labels


def _rasterize_single_svg(svg_path: Path, tmpd: Path, scale: float = 6.0):
    out_png = tmpd / "rendered.png"
    if out_png.exists():
        out_png.unlink()

    try:
        import cairosvg
        cairosvg.svg2png(url=str(svg_path), write_to=str(out_png), scale=scale, background_color="white")
        if out_png.is_file():
            return out_png, "cairosvg"
    except Exception:
        pass

    if shutil.which("rsvg-convert"):
        r = subprocess.run(
            ["rsvg-convert", "-z", str(scale), "-b", "white", "-o", str(out_png), str(svg_path)],
            capture_output=True, text=True
        )
        if r.returncode == 0 and out_png.is_file():
            return out_png, "rsvg-convert"

    if shutil.which("inkscape"):
        r = subprocess.run(
            ["inkscape", str(svg_path), "--export-type=png", "--export-dpi=600",
             "--export-background=white", f"--export-filename={out_png}"],
            capture_output=True, text=True
        )
        if r.returncode == 0 and out_png.is_file():
            return out_png, "inkscape"

    if shutil.which("qlmanage"):
        for old in tmpd.glob("*.png"):
            old.unlink()
        r = subprocess.run(
            ["qlmanage", "-t", "-s", "3800", "-o", str(tmpd), str(svg_path)],
            capture_output=True, text=True
        )
        ql_pngs = list(tmpd.glob("*.png"))
        if r.returncode == 0 and ql_pngs:
            return ql_pngs[0], "qlmanage(origin-normalized)"

    raise RuntimeError(
        f"Unable to rasterize SVG {svg_path}. Install librsvg (`brew install librsvg`) "
        "or cairosvg (`pip install cairosvg`)."
    )


def pad_rgb_to_target_aspect(arr: np.ndarray, target_aspect: float = 1.48) -> np.ndarray:
    h, w = arr.shape[:2]
    cur_aspect = w / float(max(1, h))
    if abs(cur_aspect - target_aspect) < 0.02:
        return arr
    if cur_aspect < target_aspect:
        new_w = int(round(h * target_aspect))
        pad_total = max(0, new_w - w)
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        return np.pad(arr, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=255)
    else:
        new_h = int(round(w / target_aspect))
        pad_total = max(0, new_h - h)
        pad_t = pad_total // 2
        pad_b = pad_total - pad_t
        return np.pad(arr, ((pad_t, pad_b), (0, 0), (0, 0)), mode="constant", constant_values=255)


def render_svg_to_tight_rgb(svg_path: Path, scale: float = 6.0, pad_px: int = 24, target_aspect: float = 1.48) -> np.ndarray:
    use_square = not (shutil.which("rsvg-convert") or shutil.which("inkscape"))
    try:
        import cairosvg  # noqa: F401
        use_square = False
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as tmpd_str:
        tmpd = Path(tmpd_str)
        patched_svg = tmpd / "patched.svg"

        box, n_circles, labels = _write_unclipped_svg(svg_path, patched_svg, box_override=None, square_pad=use_square)
        arr = None
        backend_used = None
        edge_clean = False

        # Iterative pixel border check: expand canvas automatically if any ink touches any edge
        for attempt in range(5):
            out_png, backend_used = _rasterize_single_svg(patched_svg, tmpd, scale=scale)
            im = Image.open(out_png).convert("RGBA")
            white_bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            arr = np.asarray(Image.alpha_composite(white_bg, im).convert("RGB"))

            b = 4
            touch_top = bool(np.any(arr[:b, :, :] < 248))
            touch_bot = bool(np.any(arr[-b:, :, :] < 248))
            touch_left = bool(np.any(arr[:, :b, :] < 248))
            touch_right = bool(np.any(arr[:, -b:, :] < 248))

            if not (touch_top or touch_bot or touch_left or touch_right):
                edge_clean = True
                break

            vx, vy, vw, vh = box
            grow_x = vw * 0.40
            grow_y = vh * 0.40
            if touch_left:
                vx -= grow_x
                vw += grow_x
            if touch_right:
                vw += grow_x
            if touch_top:
                vy -= grow_y
                vh += grow_y
            if touch_bot:
                vh += grow_y
            box, n_circles, labels = _write_unclipped_svg(
                svg_path, patched_svg, box_override=(vx, vy, vw, vh), square_pad=use_square
            )

    nonwhite = np.any(arr < 250, axis=2)
    if np.any(nonwhite):
        ys, xs = np.where(nonwhite)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(arr.shape[0], int(ys.max()) + pad_px)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(arr.shape[1], int(xs.max()) + pad_px)
        arr = arr[y0:y1, x0:x1]

    print(
        f"  [SVG AUDIT] {svg_path.name} | backend={backend_used} | borders_clean={edge_clean} | "
        f"nodes={n_circles} | labels={labels} | cropped_px={arr.shape[1]}x{arr.shape[0]}"
    )

    if target_aspect is not None:
        arr = pad_rgb_to_target_aspect(arr, target_aspect=target_aspect)
    return arr


def load_asr_summary_df() -> pd.DataFrame:
    asr_csv = RESULTS_MAC / "part5b_phylo_asr" / "full" / "2026-11-29_part5b_asr_summary_full.csv"
    if not asr_csv.is_file():
        hits = list((RESULTS_MAC / "part5b_phylo_asr").rglob("2026-11-29_part5b_asr_summary_full.csv"))
        if not hits:
            raise FileNotFoundError("Missing 2026-11-29_part5b_asr_summary_full.csv")
        asr_csv = hits[0]
    return pd.read_csv(asr_csv)


def format_seed42_asr_subtitle(asr_df: pd.DataFrame, lineage: str, tag_prefix: str, trait: str) -> str:
    sub = asr_df[
        (asr_df["lineage"] == lineage)
        & (asr_df["dataset_tag"].str.startswith(tag_prefix))
        & (asr_df["seed"] == 42)
        & (asr_df["tree_variant"] == "iqtree_full")
        & (asr_df["trait"] == trait)
    ]
    if sub.empty:
        return "Seed 42 IQ-TREE 3 full tree"
    r = sub.iloc[0]
    mrca = str(r["pastml_ingroup_MRCA"]).strip()
    gains = int(r["pastml_gains_def"])
    losses = int(r["pastml_losses_def"])
    raw_sizes = str(r.get("gain_cluster_sizes_top5", "[]")).strip()
    try:
        sizes = ast.literal_eval(raw_sizes)
    except Exception:
        sizes = []
    size_str = f"; top gain clades: {', '.join(str(x) for x in sizes)} tips" if sizes else ""
    return f"Seed 42 IQ-TREE 3: root {mrca} | {gains} gains, {losses} losses{size_str}"


# ==============================================================================
# 3. HEADLESS PYMOL RUNNER FOR FIG S2 AND FIG S3
# ==============================================================================
def run_or_load_pymol_s2_s3(skip_pymol: bool = False) -> dict:
    metrics_path = STAGING_DIR / "figs_s2_s3_pymol_metrics.json"
    if skip_pymol:
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"--skip-pymol was set, but staged metrics were not found at {metrics_path}. "
                "Run without --skip-pymol first."
            )
        with open(metrics_path) as f:
            return json.load(f)

    pymol_bin = shutil.which("pymol")
    if not pymol_bin:
        mac_app = "/Applications/PyMOL.app/Contents/MacOS/PyMOL"
        if os.path.exists(mac_app):
            pymol_bin = mac_app

    if not pymol_bin:
        raise FileNotFoundError(
            "PyMOL binary not found on PATH or /Applications/PyMOL.app. "
            "Run render_figs_s2_s3_pymol.py in your PyMOL environment and then rerun with --skip-pymol."
        )
    if not PYMOL_S2_S3_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing companion PyMOL script: {PYMOL_S2_S3_SCRIPT}")

    env = os.environ.copy()
    env["N1_PROJECT_ROOT"] = str(PROJECT_ROOT)
    print(f"[PYMOL] Launching headless render for Fig S2 & Fig S3 using {pymol_bin} ...")
    r = subprocess.run([pymol_bin, "-cq", str(PYMOL_S2_S3_SCRIPT)], env=env, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout.strip())
    if r.returncode != 0:
        raise RuntimeError(f"Headless PyMOL failed (code {r.returncode}):\n{r.stderr}")

    with open(metrics_path) as f:
        return json.load(f)


# ==============================================================================
# 4. FIG 1: ANTIBODY FOOTPRINT CONSERVATION HEATMAP
# ==============================================================================
def build_fig1():
    print("[BUILD] Fig1 ...")
    csv_path = RESULTS_MAC / "part4_footprints_sequons" / "2026-11-23_footprint_conservation_by_lineage.csv"
    cons = pd.read_csv(csv_path, dtype={"canonical_6Q23_number": str})

    order = (
        cons[["canonical_6Q23_number", "alignment_column_zero_based"]]
        .drop_duplicates()
        .sort_values("alignment_column_zero_based")["canonical_6Q23_number"]
        .tolist()
    )

    panel_specs = [
        ("ea1-N1", "(a)", "Eurasian-Origin (ea) N1"),
        ("am4N1", "(b)", "North American-Origin (am) N1"),
        ("H1N1pdm09_ref", "(c)", "Seasonal H1N1pdm09 Reference"),
    ]
    ab_order = ["1G01", "FNI9", "Z2B3"]
    ab_labels = ["1G01", "FNI9", "Z2B3*"]

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#E8E8E8")

    fig, axes = plt.subplots(
        len(panel_specs), 1,
        figsize=(max(12.4, len(order) * 0.36), 8.4),
        dpi=600,
        sharex=True,
    )
    fig.subplots_adjust(left=0.075, right=0.895, top=0.94, bottom=0.165, hspace=0.30)

    im = None
    for ax, (lin, badge, title) in zip(axes, panel_specs):
        sub = cons[cons["lineage"] == lin]
        piv_frac = sub.pivot(index="antibody", columns="canonical_6Q23_number", values="consensus_fraction").reindex(
            index=ab_order, columns=order
        )
        piv_aa = sub.pivot(index="antibody", columns="canonical_6Q23_number", values="consensus").reindex(
            index=ab_order, columns=order
        )
        piv_ref = sub.pivot(index="antibody", columns="canonical_6Q23_number", values="reference_aa").reindex(
            index=ab_order, columns=order
        )

        im = ax.imshow(piv_frac.values, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap)
        ax.set_yticks(range(len(ab_order)))
        ax.set_yticklabels(ab_labels, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.text(-0.045, 1.07, badge, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")

        for r_idx in range(len(ab_order)):
            for c_idx in range(len(order)):
                val = piv_frac.values[r_idx, c_idx]
                if pd.isna(val):
                    continue
                aa_val = str(piv_aa.values[r_idx, c_idx]).strip()
                ref_val = str(piv_ref.values[r_idx, c_idx]).strip()
                if (aa_val and ref_val and aa_val != ref_val) or (val < 0.98):
                    txt_color = "white" if val < 0.65 else "#111111"
                    ax.text(
                        c_idx, r_idx, aa_val,
                        ha="center", va="center",
                        fontsize=8.2, fontweight="bold", color=txt_color
                    )

    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels(order, rotation=90, fontsize=9.5)
    axes[-1].set_xlabel("Canonical 6Q23 N1 Residue Position", fontsize=11, fontweight="bold", labelpad=8)

    # Align colorbar exactly from bottom of panel (c) to top of panel (a)
    cbar_ax = fig.add_axes([0.915, 0.165, 0.018, 0.775])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Consensus Residue Fraction", fontsize=10.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=9.5)

    center_x = 0.5 * (0.075 + 0.895)
    legend_handles = [
        Patch(facecolor="#E8E8E8", edgecolor="#888888", label="Outside 4.0 \u00c5 antibody footprint"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", frameon=False, fontsize=9.2,
        bbox_to_anchor=(center_x, 0.046)
    )
    fig.text(
        center_x, 0.018,
        "*Z2B3 contacts transferred from N9 (PDB 6LXJ). Cell letters mark consensus residues differing from PDB 6Q23 or below 0.98 conservation.",
        fontsize=8.9, color="#222222", va="center", ha="center"
    )
    save_fig_all_formats(fig, "Fig1")


# ==============================================================================
# 5. FIG 2 & FIG S5: STRUCTURAL PLATES (EXACT PATH OF assemble_main_structural_figure.py)
# ==============================================================================
def clean_structural_title(raw_title: str) -> str:
    t = raw_title
    t = re.sub(r"\bCTRL[\s_]+6Q23\b", "6Q23 ref", t)
    t = re.sub(r"\bD11\b", "D1.1", t)
    t = re.sub(r"\bZ2B3\b(?!\*)", "Z2B3*", t)
    t = t.replace("N269POS", "N269+ WT").replace("N269NEG", "N269\u2212 iso")
    t = t.replace("D1.1 N269+ Apo", "D1.1 N269+ WT Apo")
    return t


def format_structural_subtitle(rec: dict) -> str:
    parts = []
    for s in rec["sites"]:
        if s["n_pairs_le_2_5A"] > 0:
            parts.append(
                f"N{s['asn']}: {s['short_category']} ({s['min_dist_A']:.2f} \u00c5; "
                f"{s['n_pairs_le_2_0A']} \u22642.0 \u00c5, {s['n_pairs_le_2_5A']} \u22642.5 \u00c5)"
            )
        else:
            parts.append(f"N{s['asn']}: {s['short_category']} ({s['min_dist_A']:.2f} \u00c5)")
    return " | ".join(parts)


def resolve_panel_png_path(rec: dict, use_labeled: bool = False) -> Path:
    key = "labeled_png" if use_labeled else "clean_png"
    sub_dir = "day9_pub_panels_labeled" if use_labeled else "day9_pub_panels_clean"
    raw_png_path = rec[key]
    p = Path(raw_png_path)
    if p.is_file():
        return p
    alt = RESULTS_MAC / "part5_models_clashes" / sub_dir / p.name
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"PyMOL panel PNG not found: {raw_png_path} or {alt}")


def assemble_structural_plate(group_recs, nrows, ncols, figsize, out_stem, footer_note, use_labeled=False):
    badges = [f"({chr(ord('a') + i)})" for i in range(len(group_recs))]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=600)
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for ax, rec, badge in zip(axes_flat, group_recs, badges):
        img_path = resolve_panel_png_path(rec, use_labeled=use_labeled)
        img = mpimg.imread(str(img_path))
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)

        ax.text(
            0.02, 0.97, badge,
            transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
        )
        ax.set_title(
            f"{clean_structural_title(rec['title'])}\n{format_structural_subtitle(rec)}",
            fontsize=9.3, fontweight="bold", pad=8, loc="left", color="#111111",
        )

    gly_tags = sorted({r.get("glycan", "") for r in group_recs if r.get("glycan")})
    gly_label = "Modeled Glycan (" + " / ".join(gly_tags) + ")" if gly_tags else "Modeled Glycan"

    legend_handles = [
        Patch(facecolor="#7A7FD1", edgecolor="#444444", label="N1 NA (Chain A)"),
        Patch(facecolor="#CCCCCC", edgecolor="#444444", label="N1 NA (Chains B\u2013D)"),
        Patch(facecolor="#00CED1", edgecolor="#444444", label="Fab Heavy / Light"),
        Patch(facecolor="#FF00FF", edgecolor="#444444", label="Anchor Asn"),
        Patch(facecolor="#FF8C00", edgecolor="#444444", label=gly_label),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D62728", markersize=8,
               label="Heavy-atom contact \u22642.5 \u00c5"),
    ]

    if nrows == 2:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.915, bottom=0.105, wspace=0.05, hspace=0.25)
        leg_y, note_y, leg_cols = 0.056, 0.020, 6
    else:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.135, wspace=0.05)
        leg_y, note_y, leg_cols = 0.062, 0.018, 6 if ncols == 3 else 3

    fig.legend(
        handles=legend_handles, loc="lower center", ncol=leg_cols,
        frameon=False, fontsize=9.3, bbox_to_anchor=(0.5, leg_y),
    )
    fig.text(0.5, note_y, footer_note, ha="center", va="center", fontsize=8.5, color="#333333", linespacing=1.35)
    save_fig_all_formats(fig, out_stem, dpi=600)


def build_fig2_and_figs5(use_labeled: bool = False):
    print("[BUILD] Fig2 & FigS5 ...")
    metrics_json = RESULTS_MAC / "part5_models_clashes" / "2026-11-28_pymol_panel_live_metrics.json"
    with open(metrics_json) as f:
        records = json.load(f)

    main_recs = [r for r in records if r["figure_group"] == "main"]
    supp_recs = [r for r in records if r["figure_group"] == "supp"]
    assert len(main_recs) == 6, f"Expected 6 main panels in metrics JSON, got {len(main_recs)}"

    p3 = main_recs[2]
    p3_site = p3["sites"][0]
    p3_gly = str(p3.get("glycan", "")).upper()
    p3_dist = float(p3_site["min_dist_A"])
    p3_p25 = int(p3_site["n_pairs_le_2_5A"])
    assert p3_gly == "G2F" and abs(p3_dist - 0.85) <= 0.03 and p3_p25 == 17, (
        f"STOP: Panel 3 in {metrics_json.name} does not match standardized G2F render "
        f"(got glycan={p3_gly}, dist={p3_dist}, pairs={p3_p25})."
    )
    print(f"  Verified Panel 3 G2F guard: glycan={p3_gly}, min_dist={p3_dist:.2f} A, pairs<=2.5A={p3_p25}")

    main_footer = (
        "Clash thresholds (glycan\u2013Fab heavy atoms): severe clash, \u22655 pairs \u22642.0 \u00c5 or \u226515 pairs \u22642.5 \u00c5; "
        "moderate contact, \u22651 pair \u22642.5 \u00c5 or \u226510 pairs \u22643.0 \u00c5; no clash, 0 pairs \u22642.5 \u00c5 and <10 pairs \u22643.0 \u00c5.\n"
        "Holo (complex-aware) grafting was performed for 1G01 only (*Z2B3 in panel (f) is transferred from N9 and modeled apo only)."
    )
    supp_footer = (
        "Clash thresholds (glycan\u2013Fab heavy atoms): severe clash, \u22655 pairs \u22642.0 \u00c5 or \u226515 pairs \u22642.5 \u00c5; "
        "moderate contact, \u22651 pair \u22642.5 \u00c5 or \u226510 pairs \u22643.0 \u00c5; no clash, 0 pairs \u22642.5 \u00c5 and <10 pairs \u22643.0 \u00c5."
    )

    assemble_structural_plate(main_recs, 2, 3, (15.5, 10.1), "Fig2", main_footer, use_labeled=use_labeled)

    if len(supp_recs) == 3:
        assemble_structural_plate(supp_recs, 1, 3, (15.5, 5.65), "FigS5", supp_footer, use_labeled=use_labeled)
    elif len(supp_recs) == 2:
        assemble_structural_plate(supp_recs, 1, 2, (11.5, 5.65), "FigS5", supp_footer, use_labeled=use_labeled)
    else:
        raise ValueError(f"Unexpected supplementary panel count in {metrics_json.name}: {len(supp_recs)}")


# ==============================================================================
# 6. FIG 3: 43-BUILD APO STERIC CLASHES & FOOTPRINT SASA SHIELDING HEATMAPS
# ==============================================================================
MODEL_DISPLAY_MAP = {
    "CTRL_6Q23": "6Q23 ref",
    "CTRL_6Q23_S364N_BENCH": "6Q23 S364N bench",
    "CTRL_6Q23_NULL_S1": "6Q23 Null S1 (N396)",
    "CTRL_6Q23_NULL_S2": "6Q23 Null S2 (N265)",
    "CTRL_6Q23_NULL_S3": "6Q23 Null S3 (N212)",
    "CTRL_6Q23_NULL_S4": "6Q23 Null S4 (N384)",
    "B313_WT": "B3.13 WT",
    "D11_N269NEG_ISO": "D1.1 N269\u2212 iso",
    "D11_N269POS_WT": "D1.1 N269+ WT",
    "D11_K143N_ISO": "D1.1 K143N iso",
}
MODEL_GROUP_ORDER = list(MODEL_DISPLAY_MAP.keys())


def format_model_tag_readable(model_id: str, glycan_type: str, conformer: str) -> str:
    base = MODEL_DISPLAY_MAP.get(model_id, model_id.replace("_", " "))
    return f"{base}  {glycan_type} {conformer}"


def build_fig3():
    print("[BUILD] Fig3 ...")
    clash_csv = RESULTS_MAC / "part5_models_clashes" / "2026-11-26_day9_steric_occlusion_metrics.csv"
    sasa_csv = RESULTS_MAC / "part5_models_clashes" / "2026-11-26_day9_footprint_sasa_shielding.csv"

    clash = pd.read_csv(clash_csv)
    sasa = pd.read_csv(sasa_csv)

    ab_order = ["1G01", "FNI9", "Z2B3"]
    ab_labels = ["1G01", "FNI9", "Z2B3*"]

    clash_agg = clash.groupby(["model_tag", "model_id", "glycan_type", "antibody"], as_index=False).agg(
        c20=("n_pairs_le_2_0A", "sum"),
        c25=("n_pairs_le_2_5A", "sum"),
        c30=("n_pairs_le_3_0A", "sum"),
    )

    meta_rows = sasa[["model_tag", "model_id", "glycan_type"]].drop_duplicates().copy()
    meta_rows["conformer"] = meta_rows["model_tag"].str.extract(r"_(c\d+)$")[0].fillna("c1")
    meta_rows["grp_rank"] = meta_rows["model_id"].map({m: i for i, m in enumerate(MODEL_GROUP_ORDER)}).fillna(99)
    meta_rows["gly_rank"] = meta_rows["glycan_type"].map({"G2F": 0, "Man5": 1}).fillna(2)
    meta_rows = meta_rows.sort_values(["grp_rank", "gly_rank", "conformer"]).reset_index(drop=True)
    assert len(meta_rows) == 43, f"Expected 43 apo builds for Fig3, found {len(meta_rows)}"

    tag_order = meta_rows["model_tag"].tolist()
    y_labels = [
        format_model_tag_readable(r.model_id, r.glycan_type, r.conformer)
        for r in meta_rows.itertuples()
    ]

    group_breaks = [
        i - 0.5 for i in range(1, len(meta_rows))
        if meta_rows.loc[i, "model_id"] != meta_rows.loc[i - 1, "model_id"]
    ]

    p_c20 = clash_agg.pivot(index="model_tag", columns="antibody", values="c20").reindex(index=tag_order, columns=ab_order).fillna(0)
    p_c25 = clash_agg.pivot(index="model_tag", columns="antibody", values="c25").reindex(index=tag_order, columns=ab_order).fillna(0)
    p_c30 = clash_agg.pivot(index="model_tag", columns="antibody", values="c30").reindex(index=tag_order, columns=ab_order).fillna(0)
    p_sasa = sasa.pivot(index="model_tag", columns="antibody", values="pct_footprint_sasa_buried").reindex(
        index=tag_order, columns=ab_order
    ).fillna(0.0)

    fig = plt.figure(figsize=(12.8, 14.2), dpi=600)
    gs = gridspec.GridSpec(1, 5, width_ratios=[1.0, 0.065, 0.36, 1.0, 0.065], wspace=0.07)
    ax1 = fig.add_subplot(gs[0, 0])
    cax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 3], sharey=ax1)
    cax2 = fig.add_subplot(gs[0, 4])

    vmax_clash = max(200.0, float(p_c25.values.max()))
    im1 = ax1.imshow(p_c25.values, aspect="auto", cmap="Reds", vmin=0.0, vmax=vmax_clash)
    im2 = ax2.imshow(p_sasa.values, aspect="auto", cmap="YlOrBr", vmin=0.0, vmax=10.0)

    ax1.set_yticks(range(len(tag_order)))
    ax1.set_yticklabels(y_labels, fontsize=8.5)
    ax1.set_ylabel("Glycosylated Tetramer Model (43 Apo Builds)", fontsize=10.5, fontweight="bold", labelpad=8)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)

    for ax, title, badge in [
        (ax1, "Apo Glycan\u2013Fab Heavy-Atom Clashes\n(\u22642.0 / \u22642.5 / \u22643.0 \u00c5)", "(a)"),
        (ax2, "Footprint SASA Buried\nby Glycans (%)", "(b)"),
    ]:
        ax.set_xticks(range(len(ab_order)))
        ax.set_xticklabels(ab_labels, fontsize=10, fontweight="bold")
        ax.set_xlabel("Antibody", fontsize=10, fontweight="bold", labelpad=6)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=12)
        ax.text(-0.04, 1.045, badge, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")
        for yb in group_breaks:
            ax.axhline(yb, color="#666666", linewidth=0.85, alpha=0.85)

    for r in range(len(tag_order)):
        for c in range(len(ab_order)):
            v20, v25, v30 = int(p_c20.values[r, c]), int(p_c25.values[r, c]), int(p_c30.values[r, c])
            txt1 = f"{v20}/{v25}/{v30}"
            col1 = "white" if v25 >= 0.50 * vmax_clash else "#111111"
            ax1.text(c, r, txt1, ha="center", va="center", fontsize=7.6, color=col1,
                     fontweight="bold" if v25 >= 15 else "normal")

            vs = float(p_sasa.values[r, c])
            txt2 = f"{vs:.1f}%"
            col2 = "white" if vs >= 5.5 else "#111111"
            ax2.text(c, r, txt2, ha="center", va="center", fontsize=7.8, color=col2,
                     fontweight="bold" if vs >= 3.5 else "normal")

    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_label("Clash Pairs (\u2264 2.5 \u00c5)", fontsize=9.8, fontweight="bold", labelpad=6)
    cb1.ax.tick_params(labelsize=8.8)

    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label("Footprint SASA Buried (%)", fontsize=9.8, fontweight="bold", labelpad=6)
    cb2.ax.tick_params(labelsize=8.8)

    fig.subplots_adjust(left=0.20, right=0.92, top=0.925, bottom=0.075)
    fig.text(
        0.50, 0.020,
        "*Z2B3 transferred from N9 (PDB 6LXJ; apo only). Horizontal lines separate construct groups.",
        ha="center", va="center", fontsize=9.0, color="#333333"
    )
    save_fig_all_formats(fig, "Fig3")


# ==============================================================================
# 7. FIG 4: MONTHLY D1.1 / D1.8 SWEEPS + AM4N1 SEED 42 PASTML SCHEMATICS
# ==============================================================================
def load_monthly_d11_d18_table() -> pd.DataFrame:
    pool_csv = RESULTS_MAC / "part5b_phylo_asr" / "2026-11-29_part5b_verified_nuc_pool.csv"
    if pool_csv.is_file():
        df = pd.read_csv(pool_csv, low_memory=False)
        if "sid" in df.columns:
            sort_col = "acc" if "acc" in df.columns else df.columns[0]
            df = df.sort_values(sort_col).drop_duplicates("sid", keep="first")
        ym_col = "ym" if "ym" in df.columns else ("month" if "month" in df.columns else None)
        motif_col = "motif_269_271" if "motif_269_271" in df.columns else None
        if ym_col and motif_col and "genotype" in df.columns:
            out = df[df["genotype"].isin(["D1.1", "D1.8"])].copy()
            out["ym"] = out[ym_col].astype(str).str.strip()
            out["motif"] = out[motif_col].astype(str).str.strip().str.upper()
            return out[["genotype", "ym", "motif"]]

    master_csv = RESULTS_MAC / "part3_alignments_numbering" / "2026-11-23_n1_master_with_lineage_genotype.csv"
    aln_fa = PROJECT_ROOT / "02_alignments" / "2026-11-23_n1_all_aln.fasta"
    num_csv = RESULTS_MAC / "part3_alignments_numbering" / "2026-11-23_numbering_table.csv"

    num = pd.read_csv(num_csv, dtype=str)
    col_269 = int(float(num.loc[num["6Q23_num"].str.strip() == "269", "col"].iloc[0]))

    meta = pd.read_csv(master_csv, dtype={"acc": str, "sid": str}, low_memory=False)
    qc_ok = meta["qc_pass"].astype(str).str.lower().isin(["true", "1"])
    is_eval = meta["sets"].astype(str).str.contains(r"\beval\b", na=False)
    sub = meta[qc_ok & is_eval & (meta["genotype_status"] == "genotyped") & meta["genotype"].isin(["D1.1", "D1.8"])].copy()
    sub = sub.sort_values("acc").drop_duplicates("sid", keep="first")
    want_accs = set(sub["acc"].tolist())

    motifs = {}
    cur_acc, chunks = None, []
    with open(aln_fa) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur_acc in want_accs:
                    seq = "".join(chunks).upper()
                    tri = [ch for ch in seq[col_269:] if ch != "-"][:3]
                    motifs[cur_acc] = "".join(tri)
                cur_acc = line[1:].split()[0]
                chunks = []
            elif cur_acc in want_accs:
                chunks.append(line)
        if cur_acc in want_accs:
            seq = "".join(chunks).upper()
            tri = [ch for ch in seq[col_269:] if ch != "-"][:3]
            motifs[cur_acc] = "".join(tri)

    sub["ym"] = sub["month"].astype(str).str.strip()
    sub["motif"] = sub["acc"].map(motifs).fillna("OTHER")
    return sub[["genotype", "ym", "motif"]]


def plot_temporal_sweep_stack(ax_bar, ax_line, df_geno: pd.DataFrame, geno_name: str, badge: str, legend_loc: str):
    total_n = len(df_geno)
    valid = df_geno[df_geno["ym"].str.match(r"^\d{4}-\d{2}$", na=False)].copy()
    valid["cat"] = np.where(valid["motif"] == "NAP", "NAP", np.where(valid["motif"] == "NAS", "NAS", "Other"))

    all_months = [str(p) for p in pd.period_range(valid["ym"].min(), valid["ym"].max(), freq="M")]
    ct = pd.crosstab(valid["ym"], valid["cat"]).reindex(index=all_months, fill_value=0)
    for col in ("NAP", "NAS", "Other"):
        if col not in ct.columns:
            ct[col] = 0

    totals = ct["NAP"] + ct["NAS"] + ct["Other"]
    nas_pct = np.where(totals > 0, 100.0 * ct["NAS"] / totals, np.nan)
    x = np.arange(len(all_months))

    ax_bar.bar(x, ct["NAP"], width=0.76, color="#9AA5B1", label="NAP (ancestral, no sequon)")
    ax_bar.bar(x, ct["NAS"], width=0.76, bottom=ct["NAP"], color="#2B6CB0", label="NAS (P271S sequon)")
    ax_bar.bar(x, ct["Other"], width=0.76, bottom=ct["NAP"] + ct["NAS"], color="#DD6B20", label="Other motif")
    ax_bar.set_ylim(0, max(10.0, float(totals.max()) * 1.24))
    ax_bar.set_ylabel("Unique Isolates\n(Surveillance Count)", fontsize=9.2, fontweight="bold")
    ax_bar.set_title(f"{geno_name} Monthly Surveillance Counts & NAS Share (n = {total_n:,})",
                     fontsize=10.5, fontweight="bold", pad=10)
    ax_bar.text(-0.08, 1.07, badge, transform=ax_bar.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(frameon=False, fontsize=8.2, loc=legend_loc)
    plt.setp(ax_bar.get_xticklabels(), visible=False)

    valid_mask = totals.values > 0
    ge5_mask = totals.values >= 5
    lt5_mask = (totals.values >= 1) & (totals.values < 5)

    ax_line.plot(x[valid_mask], nas_pct[valid_mask], color="#2B6CB0", linewidth=1.6, zorder=2)
    if np.any(ge5_mask):
        ax_line.scatter(x[ge5_mask], nas_pct[ge5_mask], s=32, color="#2B6CB0", edgecolor="#1A365D",
                        linewidth=0.7, zorder=4, label="Months with n \u2265 5")
    if np.any(lt5_mask):
        ax_line.scatter(x[lt5_mask], nas_pct[lt5_mask], s=32, facecolor="white", edgecolor="#2B6CB0",
                        linewidth=1.3, zorder=4, label="Months with 1 \u2264 n < 5")

    ax_line.set_ylim(-6, 108)
    ax_line.set_yticks([0, 20, 40, 60, 80, 100])
    ax_line.set_ylabel("NAS Share\n(% of Surveillance Isolates)", fontsize=9.0, fontweight="bold")
    ax_line.set_xticks(x)
    step = 2 if len(all_months) > 18 else 1
    tick_lbls = [m if i % step == 0 else "" for i, m in enumerate(all_months)]
    ax_line.set_xticklabels(tick_lbls, rotation=45, ha="right", fontsize=8.0)
    ax_line.spines["top"].set_visible(False)
    ax_line.spines["right"].set_visible(False)
    ax_line.grid(axis="y", linestyle="--", alpha=0.35)
    ax_line.legend(frameon=False, fontsize=8.0, loc="lower right")


def build_fig4():
    print("[BUILD] Fig4 ...")
    pool = load_monthly_d11_d18_table()
    d11 = pool[pool["genotype"] == "D1.1"]
    d18 = pool[pool["genotype"] == "D1.8"]
    print(f"  Loaded monthly pool counts: D1.1={len(d11):,}, D1.8={len(d18):,}")

    asr_df = load_asr_summary_df()
    sub_c = format_seed42_asr_subtitle(asr_df, "am4N1", "am4N1_TrackA_strat", "aa271_grp")
    sub_d = format_seed42_asr_subtitle(asr_df, "am4N1", "am4N1_TrackB_K143N", "K143N_state")

    svg_c = find_pastml_svg("2026-11-29_PastML_am4N1_TrackA_s42_aa271.svg")
    svg_d = find_pastml_svg("2026-11-29_PastML_am4N1_TrackB_s42_K143N.svg")
    img_c = render_svg_to_tight_rgb(svg_c, scale=6.0, target_aspect=1.48)
    img_d = render_svg_to_tight_rgb(svg_d, scale=6.0, target_aspect=1.48)

    fig = plt.figure(figsize=(15.4, 12.0), dpi=600)
    outer = gridspec.GridSpec(2, 2, height_ratios=[1.04, 1.04], hspace=0.38, wspace=0.22)

    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.35, 1.0], hspace=0.08)
    ax_a_bar = fig.add_subplot(gs_a[0])
    ax_a_line = fig.add_subplot(gs_a[1], sharex=ax_a_bar)
    plot_temporal_sweep_stack(ax_a_bar, ax_a_line, d11, "D1.1", "(a)", legend_loc="upper left")

    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.35, 1.0], hspace=0.08)
    ax_b_bar = fig.add_subplot(gs_b[0])
    ax_b_line = fig.add_subplot(gs_b[1], sharex=ax_b_bar)
    plot_temporal_sweep_stack(ax_b_bar, ax_b_line, d18, "D1.8", "(b)", legend_loc="upper right")

    for spec, img, badge, main_t, sub_t in [
        (outer[1, 0], img_c, "(c)", "am4N1 Track A: Position 271 PastML Schematic", sub_c),
        (outer[1, 1], img_d, "(d)", "am4N1 Track B: K143N PastML Schematic", sub_d),
    ]:
        ax = fig.add_subplot(spec)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)
        ax.set_title(f"{main_t}\n{sub_t}", fontsize=9.4, fontweight="bold", pad=10, color="#111111")
        ax.text(-0.06, 1.055, badge, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")

    fig.subplots_adjust(left=0.075, right=0.98, top=0.94, bottom=0.055)
    center_x = 0.5 * (0.075 + 0.98)
    fig.text(
        center_x, 0.018,
        "Monthly bars and shares reflect public NCBI Virus surveillance isolates. PastML node labels indicate inferred ancestral state and tip count.",
        ha="center", va="center", fontsize=8.8, color="#333333"
    )
    save_fig_all_formats(fig, "Fig4")


# ==============================================================================
# 8. FIG S1: PAIRWISE IDENTITY & SIGNED DIFFERENCE COMPOSITE (ALL 22,575)
# ==============================================================================
def build_figs1():
    print("[BUILD] FigS1 ...")
    p3_dir = RESULTS_MAC / "part3_alignments_numbering"
    csv_path = p3_dir / "2026-11-23_n1_master_with_lineage_genotype.csv"
    if not csv_path.is_file():
        csv_path = p3_dir / "2026-11-23_n1_master_with_lineage.csv"

    df = pd.read_csv(csv_path, low_memory=False)
    qc_ok = df["qc_pass"].astype(str).str.lower().isin(["true", "1"])
    d2 = df[qc_ok].copy()
    assert len(d2) == 22575, f"Expected 22,575 passing sequences for FigS1, got {len(d2)}"

    id_ea = pd.to_numeric(d2["id_ea1"], errors="coerce").dropna()
    id_am = pd.to_numeric(d2["id_am"], errors="coerce").dropna()
    diff_all = pd.to_numeric(d2["diff"], errors="coerce").dropna()

    n_am = int((d2["lineage"] == "am4N1").sum())
    n_ea = int((d2["lineage"] == "ea1-N1").sum())
    n_mid = int(len(d2) - n_am - n_ea)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=600)

    bins_main = np.linspace(0.85, 1.00, 46)
    ax1.hist(id_ea[(id_ea >= 0.85) & (id_ea <= 1.00)], bins=bins_main, color="#2B6CB0",
             alpha=0.58, edgecolor="white", linewidth=0.5, label="ea1 Anchor (YCK48592.1)")
    ax1.hist(id_am[(id_am >= 0.85) & (id_am <= 1.00)], bins=bins_main, color="#DD6B20",
             alpha=0.55, edgecolor="white", linewidth=0.5, label="am Anchor (XLY78263.1)")
    ax1.set_xlim(0.85, 1.005)
    ax1.xaxis.set_major_locator(MultipleLocator(0.03))
    ax1.set_xlabel("Pairwise Ungapped Amino Acid Identity to Reference Anchor", fontsize=10.5, fontweight="bold", labelpad=7)
    ax1.set_ylabel("Number of Passing Sequences", fontsize=10.5, fontweight="bold", labelpad=7)
    ax1.set_title(f"Pairwise Identity Distributions (n = {len(d2):,})", fontsize=11.5, fontweight="bold", pad=10)
    ax1.text(-0.09, 1.04, "(a)", transform=ax1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=9.0, loc="upper left")

    gull_ea = id_ea[id_ea < 0.85]
    gull_am = id_am[id_am < 0.85]
    if len(gull_ea) > 0:
        ins = inset_axes(ax1, width="38%", height="34%", loc="center left",
                         bbox_to_anchor=(0.06, 0.08, 1.0, 1.0), bbox_transform=ax1.transAxes)
        lo_g = float(min(gull_ea.min(), gull_am.min())) - 0.015
        hi_g = float(max(gull_ea.max(), gull_am.max())) + 0.015
        bins_ins = np.linspace(lo_g, hi_g, 17)
        ins.hist(gull_ea, bins=bins_ins, color="#2B6CB0", alpha=0.65, edgecolor="white", linewidth=0.4)
        ins.hist(gull_am, bins=bins_ins, color="#DD6B20", alpha=0.55, edgecolor="white", linewidth=0.4)
        ins.set_xlim(lo_g, hi_g)
        ins.set_title(
            f"Divergent non-N1 gulls\n(n = {len(gull_ea)}; median {gull_ea.median():.2f})",
            fontsize=7.8, fontweight="bold"
        )
        ins.tick_params(labelsize=7.2)
        ins.spines["top"].set_visible(False)
        ins.spines["right"].set_visible(False)

    lo_d = min(-0.065, float(diff_all.min()) - 0.002)
    hi_d = max(0.065, float(diff_all.max()) + 0.002)
    bins_diff = np.linspace(lo_d, hi_d, 72)
    ax2.hist(diff_all, bins=bins_diff, color="#2B5C8F", edgecolor="white", linewidth=0.5)

    ymax = ax2.get_ylim()[1]
    line_top = ymax * 1.07
    ax2.plot([-0.02, -0.02], [0, line_top], color="#C53030", linestyle="--", linewidth=1.4,
             label="Classification cutoff (\u00b10.02)")
    ax2.plot([0.02, 0.02], [0, line_top], color="#C53030", linestyle="--", linewidth=1.4)
    ax2.set_ylim(0, ymax * 1.26)

    ax2.text(-0.044, ymax * 1.06, f"am N1\n(n = {n_am:,})", ha="center", va="top",
             fontsize=9.2, fontweight="bold", color="#1A365D")
    ax2.text(0.044, ymax * 1.06, f"ea N1\n(n = {n_ea:,})", ha="center", va="top",
             fontsize=9.2, fontweight="bold", color="#1A365D")
    ax2.text(0.0, ymax * 0.60, f"H1N1pdm09,\nnon-N1 & ambig.\n(n = {n_mid})", ha="center", va="center",
             fontsize=8.2, color="#444444",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7FAFC", edgecolor="#CBD5E0"))

    ax2.set_xlabel("Signed Pairwise Identity Difference (ea1 Anchor \u2212 am Anchor)", fontsize=10.5, fontweight="bold", labelpad=7)
    ax2.set_ylabel("Number of Passing Sequences", fontsize=10.5, fontweight="bold", labelpad=7)
    ax2.set_title(f"Bimodal Lineage Separation Margin (n = {len(d2):,})", fontsize=11.5, fontweight="bold", pad=10)
    ax2.text(-0.09, 1.04, "(b)", transform=ax2.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=9.2, loc="upper center", bbox_to_anchor=(0.5, 0.995))

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.14, wspace=0.22)
    save_fig_all_formats(fig, "FigS1")


# ==============================================================================
# 9. FIG S2 & FIG S3: WRAP HEADLESS PYMOL RENDERS WITH LIVE METRIC LEGEND BARS
# ==============================================================================
def build_figs2_and_figs3(pymol_metrics: dict):
    print("[BUILD] FigS2 ...")
    s2 = pymol_metrics["FigS2"]
    img_s2 = mpimg.imread(s2["clean_png"])
    ambig_txt = ", ".join(s2.get("ambiguous_340loop", []))

    fig, ax = plt.subplots(figsize=(9.6, 7.6), dpi=600)
    ax.imshow(img_s2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CCCCCC")
        sp.set_linewidth(0.8)
    ax.set_title(
        f"Cross-Subtype Structural Alignment: H7N9 NA (PDB 6LXJ) on H1N1pdm09 N1 (PDB 6Q23)\n"
        f"Superposition RMSD = {s2['rmsd_A']:.3f} \u00c5 across {s2['aligned_atoms']:,} refined atoms (Chain A)",
        fontsize=10.4, fontweight="bold", pad=10, color="#111111"
    )
    leg_s2 = [
        Patch(facecolor="#7A7FD1", edgecolor="#444444", label="6Q23 N1 (Chain A)"),
        Patch(facecolor="#E07A5F", edgecolor="#444444", label="6LXJ N9 (Chain A)"),
        Patch(facecolor="#00A6A6", edgecolor="#444444", label=f"{s2['n_mapped_z2b3']} Mapped Z2B3 Contacts (\u22644.0 \u00c5)"),
        Patch(facecolor="#D90368", edgecolor="#444444", label=f"340-Loop Ambiguous Sites ({ambig_txt})"),
    ]
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.10)
    fig.legend(handles=leg_s2, loc="lower center", ncol=2, frameon=False, fontsize=9.3, bbox_to_anchor=(0.5, 0.016))
    save_fig_all_formats(fig, "FigS2")

    print("[BUILD] FigS3 ...")
    s3 = pymol_metrics["FigS3"]
    img_s3 = mpimg.imread(s3["clean_png"])

    fig, ax = plt.subplots(figsize=(8.8, 9.2), dpi=600)
    ax.imshow(img_s3)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CCCCCC")
        sp.set_linewidth(0.8)
    ax.set_title(
        "AlphaFold Server Tetramer Validation vs Experimental PDB 6Q23\n"
        f"Single-Protomer C\u03b1 RMSD = {s3['monomer_ca_rmsd_A']:.3f} \u00c5 ({s3['monomer_ca_atoms']} atoms)  |  "
        f"Full-Tetramer C\u03b1 RMSD = {s3['tetramer_ca_rmsd_A']:.3f} \u00c5 ({s3['tetramer_ca_atoms']:,} atoms)",
        fontsize=10.2, fontweight="bold", pad=10, color="#111111"
    )
    # Use mathtext regular superscript for Ca2+ so macOS Arial never draws a missing-glyph box
    leg_s3 = [
        Patch(facecolor="#2B6CB0", edgecolor="#444444", label="AlphaFold 6Q23 Reference Tetramer"),
        Patch(facecolor="#C2C7CF", edgecolor="#444444", label="Experimental Crystal PDB 6Q23"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E69F00", markeredgecolor="#444444",
               markersize=9, label=r"Modeled Structural Ca$^{2+}$ Ions"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CC3333", markeredgecolor="#444444",
               markersize=7.5, label=r"Crystal Ca$^{2+}$ Ions"),
    ]
    fig.subplots_adjust(left=0.03, right=0.97, top=0.91, bottom=0.10)
    fig.legend(handles=leg_s3, loc="lower center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.016))
    save_fig_all_formats(fig, "FigS3")


# ==============================================================================
# 10. FIG S4: 3-CONFORMER CLASH BARS (+ INDIVIDUAL DOTS) & ISOGENIC ddSASA
# ==============================================================================
def build_figs4():
    print("[BUILD] FigS4 ...")
    p5_dir = RESULTS_MAC / "part5_models_clashes"
    site_summ = pd.read_csv(p5_dir / "2026-11-26_day9_multiconformer_site_summary.csv", dtype={"glycan_asn_str": str})
    clash = pd.read_csv(p5_dir / "2026-11-26_day9_steric_occlusion_metrics.csv", dtype={"glycan_asn_6Q23": str})
    iso_df = pd.read_csv(p5_dir / "2026-11-26_day9_isogenic_delta_sasa.csv")

    clash["conformer"] = clash["model_tag"].str.extract(r"_(c\d+)$")[0].fillna("c1")
    clash["glycan_asn_str"] = clash["glycan_asn_6Q23"].astype(str).str.strip()

    per_conf = clash.groupby(
        ["model_id", "glycan_type", "conformer", "antibody", "cis_or_trans", "glycan_asn_str"],
        as_index=False
    ).agg(pairs_2_5A=("n_pairs_le_2_5A", "sum"))

    plot_specs = [
        ("CTRL_6Q23",         "cis",   "146", "1G01", "6Q23 ref N146\n(cis, 1G01)"),
        ("D11_K143N_ISO",     "cis",   "143", "1G01", "D1.1 K143N N143\n(cis, 1G01)"),
        ("D11_N269POS_WT",    "cis",   "269", "1G01", "D1.1 WT N269\n(cis, 1G01)"),
        ("CTRL_6Q23_NULL_S1", "trans", "396", "1G01", "Null S1 N396\n(trans, 1G01)"),
        ("CTRL_6Q23_NULL_S4", "cis",   "384", "1G01", "Null S4 N384\n(cis, 1G01)"),
        ("D11_N269POS_WT",    "cis",   "146", "Z2B3", "D1.1 WT N146\n(cis, Z2B3*)"),
        ("D11_N269NEG_ISO",   "cis",   "146", "Z2B3", "D1.1 N269\u2212 N146\n(cis, Z2B3*)"),
    ]

    man5_means, g2f_means, man5_dots, g2f_dots, x_labels = [], [], [], [], []
    max_dot = 20.0
    for mid, ct, asn, ab, lbl in plot_specs:
        x_labels.append(lbl)
        for gt, m_list, d_list in [("Man5", man5_means, man5_dots), ("G2F", g2f_means, g2f_dots)]:
            row = site_summ[
                (site_summ["model_id"] == mid) & (site_summ["cis_or_trans"] == ct) &
                (site_summ["glycan_asn_str"] == asn) & (site_summ["antibody"] == ab) &
                (site_summ["glycan_type"] == gt)
            ]
            m_list.append(float(row["mean_pairs_2_5A"].iloc[0]) if not row.empty else 0.0)

            sub_c = per_conf[
                (per_conf["model_id"] == mid) & (per_conf["cis_or_trans"] == ct) &
                (per_conf["glycan_asn_str"] == asn) & (per_conf["antibody"] == ab) &
                (per_conf["glycan_type"] == gt)
            ].set_index("conformer")["pairs_2_5A"]
            vals = [float(sub_c.get(c, 0.0)) for c in ("c1", "c2", "c3")]
            max_dot = max(max_dot, max(vals))
            d_list.append(vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.75), dpi=600)
    x = np.arange(len(x_labels))
    w = 0.36

    ax1.bar(x - w / 2, man5_means, w, label="Man5 (mean)", color="#2B6CB0", alpha=0.88, zorder=2)
    ax1.bar(x + w / 2, g2f_means, w, label="G2F (mean)", color="#DD6B20", alpha=0.88, zorder=2)

    jitter = [-0.075, 0.0, 0.075]
    for i in range(len(x_labels)):
        for k, val in enumerate(man5_dots[i]):
            ax1.scatter(x[i] - w / 2 + jitter[k], val, s=24, facecolor="white", edgecolor="#1A365D",
                        linewidth=1.1, zorder=5, label="Individual conformers (c1\u2013c3)" if (i == 0 and k == 0) else None)
        for k, val in enumerate(g2f_dots[i]):
            ax1.scatter(x[i] + w / 2 + jitter[k], val, s=24, facecolor="white", edgecolor="#7B341E",
                        linewidth=1.1, zorder=5)

    ax1.axhline(15, color="#C53030", linestyle="--", linewidth=1.2,
                label="Severe cutoff (\u22655 pairs \u22642.0 \u00c5 or \u226515 pairs \u22642.5 \u00c5)")
    ax1.set_ylim(-6, max_dot * 1.15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, rotation=24, ha="right", fontsize=8.6)
    ax1.set_ylabel("Mean Heavy-Atom Pairs \u2264 2.5 \u00c5 (n = 3 Conformers)", fontsize=9.8, fontweight="bold")
    ax1.set_title("Apo Multi-Conformer Steric Clashes (Man5 vs G2F)", fontsize=11, fontweight="bold", pad=10)
    ax1.text(-0.08, 1.04, "(a)", transform=ax1.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    iso_m = iso_df[(iso_df["n_conf_matched"]) & (iso_df["incremental_ddSASA_A2"].abs() > 0.5)].copy()
    iso_m["ab_disp"] = iso_m["antibody"].replace({"Z2B3": "Z2B3*"})
    label_map = {
        "Effect_of_N269_sequon": "Effect of N269\nsequon",
        "K143N_swap_N143_for_N146": "K143N swap\nN143 for N146",
    }
    iso_m["comp_disp"] = iso_m["comparison"].map(lambda s: label_map.get(s, s.replace("_", " ")))
    iso_m["pair_ab"] = iso_m["comp_disp"] + "\n(" + iso_m["ab_disp"] + ")"

    desired_order = [
        "Effect of N269\nsequon\n(Z2B3*)",
        "K143N swap\nN143 for N146\n(1G01)",
        "K143N swap\nN143 for N146\n(FNI9)",
        "K143N swap\nN143 for N146\n(Z2B3*)",
    ]
    piv = iso_m.pivot(index="pair_ab", columns="glycan_type", values="incremental_ddSASA_A2").fillna(0.0)
    ordered_idx = [lbl for lbl in desired_order if lbl in piv.index] + [lbl for lbl in piv.index if lbl not in desired_order]
    piv = piv.reindex(ordered_idx)

    x2 = np.arange(len(piv.index))
    ax2.bar(x2 - w / 2, piv.get("Man5", np.zeros(len(x2))), w, label="Man5", color="#2B6CB0", alpha=0.88)
    ax2.bar(x2 + w / 2, piv.get("G2F", np.zeros(len(x2))), w, label="G2F", color="#DD6B20", alpha=0.88)
    ax2.axhline(0, color="#111111", linewidth=0.95)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(piv.index, rotation=0, ha="center", fontsize=8.8)
    ax2.set_ylabel("Incremental \u0394\u0394SASA (\u00c5\u00b2, 3-Conformer Matched)", fontsize=9.8, fontweight="bold")
    ax2.set_title("Balanced Isogenic Footprint Burial Change", fontsize=11, fontweight="bold", pad=10)
    ax2.text(-0.08, 1.04, "(b)", transform=ax2.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
    ax2.legend(frameon=False, fontsize=8.6, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.subplots_adjust(left=0.065, right=0.98, top=0.89, bottom=0.215, wspace=0.22)
    center_x = 0.5 * (0.065 + 0.98)
    fig.text(
        center_x, 0.024,
        "*Z2B3 footprint transferred from N9 (PDB 6LXJ; apo only). Open circles in (a) show individual GlycoShape conformers (c1\u2013c3); bars in (b) show differences of 3-conformer means (pairs with |\u0394\u0394SASA| \u2264 0.5 \u00c5\u00b2 omitted).",
        ha="center", va="center", fontsize=8.8, color="#333333"
    )
    save_fig_all_formats(fig, "FigS4")


# ==============================================================================
# 11. FIG S6: BRANCH-COLLAPSE SENSITIVITY + EURASIAN TRACK B PASTML SCHEMATICS
# ==============================================================================
def plot_asr_sensitivity_panel(ax, sub_df: pd.DataFrame, title: str, badge: str, use_symlog: bool, is_track_a: bool):
    variants = ["fasttree", "iqtree_full", "iqtree_ufb70", "iqtree_ufb95", "iqtree_ufb95_alrt80"]
    n_ft = int(sub_df[sub_df["tree_variant"] == "fasttree"]["seed"].nunique())
    x_labels = [
        f"FastTree\n({n_ft} seeds)",
        "IQ-TREE 3\nFull (3)",
        "IQ-TREE 3\nUFB \u2265 70 (3)",
        "IQ-TREE 3\nUFB \u2265 95 (3)",
        "IQ-TREE 3\nUFB \u2265 95 &\naLRT \u2265 80 (3)",
    ]

    ancestral_state = "P" if is_track_a else "K143N_neg"
    dx_map = {"pars": -0.18, "pastml": 0.0, "treetime": 0.18}
    legend_done = set()
    all_y = []

    for xi, var in enumerate(variants):
        vdf = sub_df[sub_df["tree_variant"] == var].sort_values("seed")
        seeds = vdf["seed"].tolist()
        if not seeds:
            continue
        offsets = np.linspace(-0.22, 0.22, len(seeds)) if len(seeds) > 1 else [0.0]

        for off, (_, r) in zip(offsets, vdf.iterrows()):
            cx = xi + off * 0.55
            pars_v = float(r["pars_soft_min_changes"])
            pml_v = float(r["pastml_gains_def"])
            tt_raw = r["treetime_gains"]
            tt_v = float(tt_raw) if pd.notna(tt_raw) and str(tt_raw).strip() not in ("", "SKIPPED") else np.nan
            root_flipped = str(r["pastml_ingroup_MRCA"]).strip() != ancestral_state

            ys_seed = [pars_v, pml_v] + ([] if np.isnan(tt_v) else [tt_v])
            all_y.extend(ys_seed)
            ax.plot([cx, cx], [min(ys_seed), max(ys_seed)], color="#A0AEC0", linewidth=1.0, alpha=0.8, zorder=1)

            ax.scatter(
                cx + dx_map["pars"] * 0.22, pars_v, s=36, color="#2B6CB0", edgecolor="white", linewidth=0.5, zorder=3,
                label="Soft-polytomy min changes (parsimony)" if "pars" not in legend_done else None
            )
            legend_done.add("pars")

            if root_flipped:
                ax.scatter(
                    cx, pml_v, s=46, marker="^", facecolor="white", edgecolor="#DD6B20", linewidth=1.4, zorder=4,
                    label="PastML gains (inferred root not ancestral)" if "pml_flip" not in legend_done else None
                )
                legend_done.add("pml_flip")
            else:
                ax.scatter(
                    cx, pml_v, s=44, marker="^", color="#DD6B20", edgecolor="white", linewidth=0.5, zorder=4,
                    label="PastML definite gains (MPPA/F81)" if "pml" not in legend_done else None
                )
                legend_done.add("pml")

            if not np.isnan(tt_v):
                ax.scatter(
                    cx + dx_map["treetime"] * 0.22, tt_v, s=34, marker="s", color="#2F855A", edgecolor="white", linewidth=0.5, zorder=3,
                    label="TreeTime MAP gains" if "tt" not in legend_done else None
                )
                legend_done.add("tt")

    max_y = max(all_y) if all_y else 15.0
    if use_symlog:
        ax.set_yscale("symlog", linthresh=5)
        ticks = [0, 1, 2, 5, 10, 30, 100, 300]
        if max_y > 300:
            ticks.append(int(np.ceil(max_y / 100.0) * 100))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.set_ylim(-0.35, max(450.0, max_y * 1.5))
        ax.set_ylabel("Inferred Ingroup Count\n(Parsimony Changes vs ML Gains) [symlog]", fontsize=9.2, fontweight="bold")
    else:
        ax.set_ylim(0, max(16.5, max_y * 1.18))
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.set_ylabel("Inferred Ingroup Count\n(Parsimony Changes vs ML Gains)", fontsize=9.2, fontweight="bold")

    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(x_labels, fontsize=8.4)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.text(-0.08, 1.045, badge, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.9, loc="upper left")


def build_figs6():
    print("[BUILD] FigS6 ...")
    asr = load_asr_summary_df()
    track_a = asr[(asr["lineage"] == "am4N1") & (asr["dataset_tag"].str.startswith("am4N1_TrackA_strat")) & (asr["trait"] == "aa271_grp")]
    track_b = asr[(asr["lineage"] == "am4N1") & (asr["dataset_tag"].str.startswith("am4N1_TrackB_K143N")) & (asr["trait"] == "K143N_state")]

    sub_c = format_seed42_asr_subtitle(asr, "ea1N1", "ea1N1_TrackB_enriched", "aa271_grp")
    sub_d = format_seed42_asr_subtitle(asr, "ea1N1", "ea1N1_TrackB_enriched", "K143N_state")

    svg_c = find_pastml_svg("2026-11-29_PastML_ea1N1_TrackB_s42_aa271.svg")
    svg_d = find_pastml_svg("2026-11-29_PastML_ea1N1_TrackB_s42_K143N.svg")
    img_c = render_svg_to_tight_rgb(svg_c, scale=6.0, target_aspect=1.48)
    img_d = render_svg_to_tight_rgb(svg_d, scale=6.0, target_aspect=1.48)

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 12.0), dpi=600, gridspec_kw={"height_ratios": [1.0, 1.05]})
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    plot_asr_sensitivity_panel(ax_a, track_a, "am4N1 Track A: P271S (P \u2192 S)", "(a)", use_symlog=True, is_track_a=True)
    plot_asr_sensitivity_panel(ax_b, track_b, "am4N1 Track B: K143N (K \u2192 N)", "(b)", use_symlog=False, is_track_a=False)

    for ax, img, badge, main_t, sub_t in [
        (ax_c, img_c, "(c)", "Eurasian ea1 N1 Track B: Position 271 PastML Schematic", sub_c),
        (ax_d, img_d, "(d)", "Eurasian ea1 N1 Track B: K143N PastML Schematic", sub_d),
    ]:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)
        ax.set_title(f"{main_t}\n{sub_t}", fontsize=9.2, fontweight="bold", pad=10, color="#111111")
        ax.text(-0.06, 1.055, badge, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")

    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.060, hspace=0.38, wspace=0.24)
    center_x = 0.5 * (0.075 + 0.98)
    fig.text(
        center_x, 0.018,
        "Vertical gray lines link methods per seed; on collapsed trees each polytomy child counts as a separate ML gain. PastML node labels show state and tip count.",
        ha="center", va="center", fontsize=8.6, color="#333333"
    )
    save_fig_all_formats(fig, "FigS6")


# ==============================================================================
# 12. SYNC FINAL SUBMISSION FIGURES TO GOOGLE DRIVE WITH SHA256 VERIFICATION
# ==============================================================================
def write_manifest_and_sync_to_drive(drive_root: Path, skip_fig2_s5: bool = False):
    final_files = sorted(
        p for p in FINAL_DIR_MAC.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".svg"}
    )
    expected_stems = ["Fig1", "Fig3", "Fig4", "FigS1", "FigS2", "FigS3", "FigS4", "FigS6"]
    if not skip_fig2_s5:
        expected_stems.extend(["Fig2", "FigS5"])
    expected_names = {f"{s}.{ext}" for s in expected_stems for ext in ("png", "pdf", "svg")}
    actual_names = {p.name for p in final_files}
    missing = sorted(expected_names - actual_names)
    if missing:
        raise RuntimeError(f"Missing expected final figure files before Drive sync: {missing}")

    manifest_rows = []
    drive_final_dir = drive_root / "05_results" / FINAL_FOLDER_NAME
    drive_final_dir.mkdir(parents=True, exist_ok=True)

    for src in final_files:
        src_hash = sha256_file(src)
        dst = drive_final_dir / src.name
        shutil.copy2(src, dst)
        dst_hash = sha256_file(dst)
        assert src_hash == dst_hash, f"SHA256 mismatch syncing {src.name} to Google Drive!"
        manifest_rows.append({
            "filename": src.name,
            "bytes": src.stat().st_size,
            "sha256_mac": src_hash,
            "sha256_drive": dst_hash,
            "verified_match": True,
        })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(FINAL_DIR_MAC / "submission_figures_sha256_manifest.csv", index=False)
    manifest_df.to_csv(drive_final_dir / "submission_figures_sha256_manifest.csv", index=False)

    if STAGING_DIR.is_dir():
        shutil.rmtree(STAGING_DIR)

    print(f"\n[SYNC COMPLETE] Verified all {len(final_files)} files:")
    print(f"  Mac   : {FINAL_DIR_MAC}")
    print(f"  Drive : {drive_final_dir}")


def parse_args():
    ap = argparse.ArgumentParser(description="Archive legacy figures, rebuild all 10 manuscript figures, and sync to Google Drive.")
    ap.add_argument("--dry-run", action="store_true", help="Preview archive actions on Mac and Drive without moving or writing files.")
    ap.add_argument("--archive", action="store_true", help="Archive legacy figures on Mac and Drive.")
    ap.add_argument("--build", action="store_true", help="Build all publication figures locally on Mac.")
    ap.add_argument("--sync", action="store_true", help="Verify SHA256 hashes and mirror final figures to mounted Google Drive.")
    ap.add_argument("--all", action="store_true", help="Run archive, build, and sync sequentially.")
    ap.add_argument("--skip-pymol", action="store_true", help="Skip headless PyMOL execution and reuse staged FigS2/FigS3 renders.")
    ap.add_argument("--skip-fig2-s5", action="store_true", help="Do not rebuild Fig2 and FigS5 (use if keeping manually annotated day9_pub_figures_vector SVGs).")
    ap.add_argument("--use-labeled-pymol", action="store_true", help="Assemble Fig2 and FigS5 from day9_pub_panels_labeled instead of day9_pub_panels_clean.")
    return ap.parse_args()


def main():
    args = parse_args()
    if not any([args.dry_run, args.archive, args.build, args.sync, args.all]):
        print("No action flag given. Run with --dry-run first, or pass --archive / --build / --sync / --all.")
        return

    print(f"Project Root     : {PROJECT_ROOT}")
    drive_root = None
    if args.dry_run or args.archive or args.sync or args.all:
        drive_root = detect_google_drive_project_root()
        print(f"Drive Root       : {drive_root}\n")

    if args.dry_run:
        archive_legacy_figures(PROJECT_ROOT, "MAC", dry_run=True)
        archive_legacy_figures(drive_root, "GOOGLE_DRIVE", dry_run=True)
        return

    if args.archive or args.all:
        archive_legacy_figures(PROJECT_ROOT, "MAC", dry_run=False)
        archive_legacy_figures(drive_root, "GOOGLE_DRIVE", dry_run=False)

    if args.build or args.all:
        pymol_metrics = run_or_load_pymol_s2_s3(skip_pymol=args.skip_pymol)
        build_fig1()
        if not args.skip_fig2_s5:
            build_fig2_and_figs5(use_labeled=args.use_labeled_pymol)
        else:
            print("[SKIP] Fig2 & FigS5 skipped by --skip-fig2-s5.")
        build_fig3()
        build_fig4()
        build_figs1()
        build_figs2_and_figs3(pymol_metrics)
        build_figs4()
        build_figs6()

    if args.sync or args.all:
        write_manifest_and_sync_to_drive(drive_root, skip_fig2_s5=args.skip_fig2_s5)


if __name__ == "__main__":
    main()
