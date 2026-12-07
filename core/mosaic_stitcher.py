"""网格拼接模块(Grid Stitcher): 对齐、光度校正、min-cut 接缝分割、窄带多频段融合。"""
from dataclasses import dataclass
from enum import Enum
import os
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

try:
    from utils.image_utils import imwrite_auto
    _IMWRITE_AUTO = True
except ImportError:
    _IMWRITE_AUTO = False

class ShootingOrder(Enum):
    BY_ROW = "byrow"
    BY_COLUMN = "bycolumn"

class GridDirection(Enum):
    UNIDIRECTIONAL = "unidirectional"
    ZIGZAG = "zigzag"

class StartCorner(Enum):
    TOP_LEFT = "topleft"
    TOP_RIGHT = "topright"
    BOTTOM_LEFT = "bottomleft"
    BOTTOM_RIGHT = "bottomright"

@dataclass
class GridSpec:
    """网格声明: 行列数 + 拍摄顺序 + 重叠率(%)。"""
    rows: int
    cols: int
    order: ShootingOrder = ShootingOrder.BY_ROW
    direction: GridDirection = GridDirection.UNIDIRECTIONAL
    start_corner: StartCorner = StartCorner.TOP_LEFT
    overlap_pct: float = 20.0

@dataclass
class AlignResult:
    """一次邻接对齐的结果。"""
    index_pair: Tuple[int, int]
    offset: Tuple[int, int]
    band_px: int
    ncc: float
    orientation: str

def _imread_unicode(path: str):
    from utils.image_utils import imread_unicode
    return imread_unicode(path, cv2.IMREAD_UNCHANGED)

def _seam_dp(diff: np.ndarray) -> np.ndarray:
    rows, cols = diff.shape
    inf, cost, back = 1e18, diff[0].astype(np.float64).copy(), np.zeros((rows, cols), dtype=np.int32)
    for r in range(1, rows):
        prev, best = cost, cost.copy()
        for delta, neighbor in ((-1, np.concatenate([[inf], prev[:-1]])), (1, np.concatenate([prev[1:], [inf]]))):
            m = neighbor < best
            best[m], back[r, m] = neighbor[m], delta
        cost = best + diff[r]
    seam = [int(np.argmin(cost))]
    for r in range(rows - 1, 0, -1):
        seam.append(int(min(max(seam[-1] + back[r, seam[-1]], 0), cols - 1)))
    seam.reverse()
    return np.array(seam)

class MosaicStitcher:
    """网格拼接器: 输入图像路径列表(网格顺序),输出无缝大图。"""

    def __init__(self, grid: GridSpec, images: List[str], blend_half_width: int = 64,
                 pyramid_levels: int = 5, ncc_scale: int = 4, bitdepth: int = 8):
        if len(images) != grid.rows * grid.cols:
            raise ValueError(f"images ({len(images)}) != grid.rows*grid.cols ({grid.rows * grid.cols})")
        self.grid, self.paths = grid, list(images)
        self.blend_half_width, self.pyramid_levels = blend_half_width, pyramid_levels
        self.ncc_scale, self.bitdepth = max(1, int(ncc_scale)), int(bitdepth)
        self.progress_cb: Optional[Callable[[int, int, str], None]] = None
        self.orient: List[str] = []

    def _progress(self, stage: int, total: int, msg: str) -> None:
        if self.progress_cb is None:
            return
        frac = int((stage + 0.5) / total * 100)
        try:
            self.progress_cb(frac, 100, f"mosaic: {msg}")
        except TypeError:
            self.progress_cb(frac, 100)

    def run(self, output_path: Optional[str] = None,
            progress_cb: Optional[Callable[[int, int, str], None]] = None
            ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """执行完整拼接。返回 (画布 u8/u16 RGB, 各图画布落位列表)。"""
        self.progress_cb = progress_cb
        imgs = self._load_stage(0, 4)
        placements, offsets, aligns = self._align_stage(imgs, 1, 4)
        imgs = self._photometric_stage(imgs, offsets, aligns, 2, 4)
        canvas = self._render_stage(imgs, offsets, aligns, 3, 4)
        maxv, out_dtype = (65535, np.uint16) if self.bitdepth == 16 else (255, np.uint8)
        out = np.clip(canvas, 0, maxv).astype(out_dtype)
        if output_path:
            self._save(output_path, out)
        return out, [(int(p[0]), int(p[1])) for p in placements]

    def shoot_order(self) -> List[int]:
        """按网格声明返回拍摄/融合访问顺序(帧索引序列)。"""
        g = self.grid
        row_range = list(reversed(range(g.rows)) if g.start_corner in (StartCorner.BOTTOM_LEFT, StartCorner.BOTTOM_RIGHT) else range(g.rows))
        col_range = list(reversed(range(g.cols)) if g.start_corner in (StartCorner.TOP_RIGHT, StartCorner.BOTTOM_RIGHT) else range(g.cols))
        by_row = g.order == ShootingOrder.BY_ROW
        outer, inner = (row_range, col_range) if by_row else (col_range, row_range)
        zigzag = g.direction != GridDirection.UNIDIRECTIONAL
        return [(a * g.cols + b) if by_row else (b * g.cols + a)
                for oi, a in enumerate(outer) for b in (list(reversed(inner)) if zigzag and oi % 2 else inner)]

    def _grid_cells(self) -> List[Tuple[int, int]]:
        return [(r, c) for r in range(self.grid.rows) for c in range(self.grid.cols)]

    def grid_edges(self) -> List[Tuple[int, int, str]]:
        """网格邻接边:(prev_k, cur_k, orient); H=右邻,V=下邻。"""
        rows, cols = self.grid.rows, self.grid.cols
        edges = []
        for r in range(rows):
            for c in range(cols):
                k = r * cols + c
                if c + 1 < cols:
                    edges.append((k, k + 1, "H"))
                if r + 1 < rows:
                    edges.append((k, k + cols, "V"))
        return edges

    def _load_stage(self, stage, total):
        self._progress(stage, total, "decoding frames")
        imgs = []
        for p in self.paths:
            if (im := _imread_unicode(p)) is None:
                raise ValueError(f"cannot decode: {p}")
            code = (cv2.COLOR_GRAY2RGB if im.ndim == 2
                    else cv2.COLOR_BGRA2RGB if im.ndim == 3 and im.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            imgs.append(cv2.cvtColor(im, code).astype(np.float32))
        self._progress(stage, total, f"decoded {len(imgs)} frames")
        return imgs

    def _align_stage(self, imgs, stage, total):
        g, cell_of = self.grid, dict(zip(self.shoot_order(), self._grid_cells()))
        placements, offsets, aligns = {0: (0, 0)}, [(0, 0)], []
        self.orient = ["V"] * len(imgs)
        edges = self.grid_edges()
        for pi, (prev_k, cur_k, orient) in enumerate(edges):
            prev, cur = imgs[prev_k], imgs[cur_k]
            if cell_of[cur_k][0] == cell_of[prev_k][0]:
                band_px, cur_orient = max(64, int(cur.shape[1] * g.overlap_pct / 100)), "H"
                ncc, dx_rel, dy_rel = self._align_H(prev, cur, band_px)
            else:
                band_px, cur_orient = max(64, int(cur.shape[0] * g.overlap_pct / 100)), "V"
                ncc, dx_rel, dy_rel = self._align_V(prev, cur, band_px)
            pos = (placements[prev_k][0] + dx_rel, placements[prev_k][1] + dy_rel)
            self.orient[cur_k] = cur_orient
            aligns.append(AlignResult((prev_k, cur_k), pos, band_px, ncc, cur_orient))
            placements[cur_k] = pos
            offsets.append(pos)
            self._progress(stage, total, f"aligned edge {pi + 1}/{len(edges)} [{orient}] NCC={ncc:.3f}")
        return [placements[k] for k in range(len(imgs))], offsets, aligns

    def _align_strip(self, prev_strip, cur_strip):
        gp = cv2.cvtColor(prev_strip, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gc = cv2.cvtColor(cur_strip, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gp /= max(float(gp.max()), 1.0)
        gc /= max(float(gc.max()), 1.0)
        return self._ncc_search(
            cv2.resize(gp, (max(1, gp.shape[1] // 4), max(1, gp.shape[0] // 4))),
            cv2.resize(gc, (max(1, gc.shape[1] // 4), max(1, gc.shape[0] // 4))))

    def _align_H(self, prev, cur, bw):
        ncc, mxl = self._align_strip(prev[:, prev.shape[1] - bw:], cur[:, :2 * bw])
        return ncc, prev.shape[1] - bw - mxl[0] * 4, mxl[1] * 4

    def _align_V(self, prev, cur, bh):
        ncc, mxl = self._align_strip(prev[prev.shape[0] - bh:, :], cur[:2 * bh, :])
        return ncc, mxl[0] * 4, prev.shape[0] - bh - mxl[1] * 4

    @staticmethod
    def _ncc_search(template, region):
        _, ncc, _, mxl = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))
        return float(ncc), mxl

    def _photometric_stage(self, imgs, offsets, aligns, stage, total):
        gains, maxv = [(1.0, 1.0, 1.0)], (65535.0 if self.bitdepth == 16 else 255.0)
        for k in range(1, len(imgs)):
            (px, py), (cx, cy), prev, cur = offsets[k - 1], offsets[k], imgs[k - 1], imgs[k]
            x_lo, y_lo = max(px, cx), max(py, cy)
            x_hi, y_hi = min(px + prev.shape[1], cx + cur.shape[1]), min(py + prev.shape[0], cy + cur.shape[0])
            if x_hi - x_lo < 200 or y_hi - y_lo < 200:
                gains.append(gains[-1])
                continue
            aa, bb = prev[y_lo - py:y_hi - py, x_lo - px:x_hi - px], cur[y_lo - cy:y_hi - cy, x_lo - cx:x_hi - cx]
            g = [np.clip(float((aa[..., c].ravel() * bb[..., c].ravel()).sum()
                               / max((bb[..., c].ravel() * bb[..., c].ravel()).sum(), 1e-6)), 0.5, 2.0)
                 for c in range(3)]
            m = sum(g) / 3
            g = [x / m for x in g]
            gains.append(tuple(g))
            imgs[k] = (imgs[k] * np.array(g)[None, None, :]).clip(0, maxv).astype(np.float32)
            self._progress(stage, total, f"photometric img{k} gains {tuple(round(x, 4) for x in g)}")
        return imgs

    def seam_dp_v(self, a, b):
        """下邻(V):逐列 DP;返回每列的接缝行号(长度=带宽)。"""
        return _seam_dp(np.abs(a.mean(axis=2) - b.mean(axis=2)).T)

    def seam_dp_h(self, a, b):
        """右邻(H):逐行 DP;返回每行的接缝列号(长度=带高)。"""
        return _seam_dp(np.abs(a.mean(axis=2) - b.mean(axis=2)))

    def blend_band(self, a, b, seam, orientation):
        rows, cols = a.shape[:2]
        half, mask = self.blend_half_width, np.zeros((rows, cols), dtype=np.float32)
        view, span, length = (mask, rows, cols) if orientation == "V" else (mask.T, cols, rows)
        seam = np.clip(seam, 0, span - 1)
        for idx in range(length):
            s = int(seam[idx])
            hi_lo, hi_hi = max(0, s - half), min(span, s + half)
            view[:hi_lo, idx] = 1.0
            if hi_hi > hi_lo:
                view[hi_lo:hi_hi, idx] = np.linspace(1, 0, hi_hi - hi_lo, dtype=np.float32)
        ga = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2BGR)
        gb = cv2.cvtColor(b.astype(np.float32), cv2.COLOR_RGB2BGR)
        pyr = []
        for _ in range(self.pyramid_levels):
            sa, sb = cv2.pyrDown(ga), cv2.pyrDown(gb)
            pyr.append((ga - cv2.pyrUp(sa, dstsize=(ga.shape[1], ga.shape[0])),
                        gb - cv2.pyrUp(sb, dstsize=(gb.shape[1], gb.shape[0]))))
            ga, gb = sa, sb
        ms = cv2.resize(mask, (ga.shape[1], ga.shape[0]), interpolation=cv2.INTER_AREA)
        out = ga * ms[..., None] + gb * (1 - ms[..., None])
        for pa, pb in reversed(pyr):
            out = cv2.pyrUp(out, dstsize=(pa.shape[1], pa.shape[0]))
            mh = cv2.resize(mask, (pa.shape[1], pa.shape[0]), interpolation=cv2.INTER_AREA)
            out = out + (pa - pb) * mh[..., None] + pb
        return np.clip(out[:, :, ::-1], 0, 65535 if self.bitdepth == 16 else 255)

    def _render_stage(self, imgs, offsets, aligns, stage, total):
        canvas_h = max(p[1] + im.shape[0] for p, im in zip(offsets, imgs))
        canvas_w = max(p[0] + im.shape[1] for p, im in zip(offsets, imgs))
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
        x0, y0 = offsets[0]
        canvas[y0:y0 + imgs[0].shape[0], x0:x0 + imgs[0].shape[1]] = imgs[0]
        self._progress(stage, total, "base image placed")
        for k in range(1, len(imgs)):
            (x_off, y_top), prev, cur = offsets[k], imgs[k - 1], imgs[k]
            band_rows = offsets[k - 1][1] + prev.shape[0] - y_top
            if band_rows <= 0:
                continue
            if self.orient[k] == "V":
                a, b = prev[prev.shape[0] - band_rows:, :], cur[:band_rows, :]
                blended = self.blend_band(a, b, self.seam_dp_v(a, b), "V")
            else:
                bw = aligns[k - 1].band_px
                a, b = prev[:, prev.shape[1] - bw:], cur[:, :bw]
                rows_n = min(a.shape[0], b.shape[0])
                blended = self.blend_band(a[:rows_n], b[:rows_n], self.seam_dp_h(a[:rows_n], b[:rows_n]), "H")
            x_lo = max(0, x_off)
            w_ins, h_ins = min(blended.shape[1], canvas_w - x_lo), min(blended.shape[0], canvas_h - y_top)
            canvas[y_top:y_top + h_ins, x_lo:x_lo + w_ins] = blended[:h_ins, :w_ins].astype(np.float32)
            if self.orient[k] == "V":
                y2 = y_top + band_rows
                rem, w2 = min(cur.shape[0] - band_rows, canvas_h - y2), min(cur.shape[1], canvas_w - x_off)
                if rem > 0 and w2 > 0:
                    canvas[y2:y2 + rem, x_off:x_off + w2] = cur[band_rows:band_rows + rem, :w2].astype(np.float32)
            else:
                x2 = x_off + bw
                if (rem_w := min(cur.shape[1] - bw, canvas_w - x2)) > 0:
                    hh = min(cur.shape[0], canvas_h - y_top)
                    canvas[y_top:y_top + hh, x2:x2 + rem_w] = cur[:hh, bw:bw + rem_w].astype(np.float32)
            self._progress(stage, total, f"blended pair {k}")
        return canvas

    def _save(self, path, out):
        rgb = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        if _IMWRITE_AUTO:
            imwrite_auto(path, rgb)
            return
        ok, encoded = cv2.imencode(os.path.splitext(path)[1] or '.png', rgb)
        if not ok:
            raise OSError(f"cannot encode output: {path}")
        encoded.tofile(path)

def stitch_folder(folder: str, rows: int, cols: int, output_path: str, **grid_kwargs) -> Tuple[np.ndarray, list]:
    """便捷入口: 目录内图像(自然排序)按网格拼接。返回 (输出, 落位)。"""
    from utils.sorting import natural_sort_key
    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    files = sorted((os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)), key=natural_sort_key)
    return MosaicStitcher(GridSpec(rows=rows, cols=cols, **grid_kwargs), files[:rows * cols]).run(output_path=output_path)
