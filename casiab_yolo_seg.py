#!/usr/bin/env python3
"""
Extracción de siluetas binarias para CASIA-B con YOLOv8/v11-seg.

Entrada (se detecta automáticamente):
  a) Videos originales:   <root>/001-bg-01-090.avi
  b) Frames extraídos:     <root>/001/bg-01/090/*.jpg|png

Salida:
  <out>/sil_full/001/bg-01/090/000123.png   máscara binaria a resolución original
  <out>/sil_norm/001/bg-01/090/000123.png   silueta normalizada estilo OpenGait (HxW)
  <out>/pkl/001/bg-01/090/090.pkl           (opcional, --pkl) arreglo uint8 [T, H, W]

Uso:
  python casiab_yolo_seg.py --root /data/CASIA-B --out /data/CASIA-B-sil \
      --model yolo11x-seg.pt --device 0 --batch 32 --pkl
"""
import argparse
import os
import pickle
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

VIDEO_EXT = {".avi", ".mp4", ".mkv", ".mov"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
NAME_RE = re.compile(r"(\d{3})-([a-z]{2}-\d{2})-(\d{3})")


# ----------------------------------------------------------------------------
# Lectura de secuencias
# ----------------------------------------------------------------------------
def discover_sequences(root: Path):
    """Devuelve lista de (sid, cond, view, fuente) para videos o carpetas de frames."""
    seqs = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXT:
            m = NAME_RE.search(p.stem)
            if m:
                seqs.append((*m.groups(), p))
    if seqs:
        return seqs
    # Estructura de carpetas sid/cond/view/
    for view_dir in sorted(root.glob("*/*/*")):
        if view_dir.is_dir() and any(f.suffix.lower() in IMG_EXT for f in view_dir.iterdir()):
            sid, cond, view = view_dir.relative_to(root).parts
            seqs.append((sid, cond, view, view_dir))
    return seqs


def iter_frames(src: Path):
    """Generador de (nombre_frame, imagen_BGR)."""
    if src.is_file():
        cap = cv2.VideoCapture(str(src))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"{i:06d}", frame
            i += 1
        cap.release()
    else:
        for f in sorted(src.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                img = cv2.imread(str(f))
                if img is not None:
                    yield f.stem, img


def batched(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


# ----------------------------------------------------------------------------
# Post-procesamiento de la máscara
# ----------------------------------------------------------------------------
def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Rellena huecos internos (regiones negras rodeadas de blanco) con flood fill desde el borde."""
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = padded.copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(ff)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(lab == k, 255, 0).astype(np.uint8)


def clean_mask(mask: np.ndarray, k_close: int, k_open: int) -> np.ndarray:
    if k_close > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    mask = fill_holes(mask)
    if k_open > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return largest_component(mask)


def select_person(result, prev_center):
    """Elige la máscara de persona: la más cercana al centro del frame anterior
    (consistencia temporal) o, si no hay referencia, la de mayor área."""
    if result.masks is None or len(result.masks) == 0:
        return None, prev_center
    masks = result.masks.data.cpu().numpy()  # [K, H, W] a resolución original (retina_masks)
    areas = masks.reshape(len(masks), -1).sum(1)
    if prev_center is not None and len(masks) > 1:
        centers = []
        for m in masks:
            ys, xs = np.nonzero(m)
            centers.append((xs.mean(), ys.mean()) if len(xs) else (1e9, 1e9))
        d = [np.hypot(c[0] - prev_center[0], c[1] - prev_center[1]) for c in centers]
        # Penaliza detecciones muy pequeñas (reflejos, personas al fondo)
        d = [di if a > 0.3 * areas.max() else 1e9 for di, a in zip(d, areas)]
        idx = int(np.argmin(d))
    else:
        idx = int(np.argmax(areas))
    m = (masks[idx] > 0.5).astype(np.uint8) * 255
    ys, xs = np.nonzero(m)
    return m, (xs.mean(), ys.mean()) if len(xs) else prev_center


# ----------------------------------------------------------------------------
# Normalización estilo OpenGait (recorte por la propia silueta, no por bbox)
# ----------------------------------------------------------------------------
def normalize_sil(mask: np.ndarray, out_h: int, out_w: int, margin: int):
    """Recorta verticalmente por la extensión real de la máscara (cabeza a pies),
    escala a altura out_h - 2*margin, centra horizontalmente por el centro de masa
    y recorta/pad a out_w. Así no se cortan cabeza ni pies."""
    ys = np.nonzero(mask.sum(1))[0]
    if len(ys) == 0:
        return None
    crop = mask[ys[0]:ys[-1] + 1]
    target_h = out_h - 2 * margin
    ratio = target_h / crop.shape[0]
    new_w = max(1, int(round(crop.shape[1] * ratio)))
    crop = cv2.resize(crop, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

    # Centro horizontal: columna donde se acumula la mitad de la masa
    col = crop.sum(0).astype(np.float64)
    x_c = int(np.searchsorted(np.cumsum(col), col.sum() / 2))

    half = out_w // 2
    pad = half + out_w  # padding suficiente para cualquier caso
    crop = np.pad(crop, ((margin, margin), (pad, pad)))
    x_c += pad
    out = crop[:, x_c - half: x_c - half + out_w]
    return ((out > 127) * 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Principal
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="yolo11x-seg.pt")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--h", type=int, default=64, help="Alto de la silueta normalizada")
    ap.add_argument("--w", type=int, default=44, help="Ancho de la silueta normalizada")
    ap.add_argument("--margin", type=int, default=2, help="Píxeles libres arriba/abajo tras normalizar")
    ap.add_argument("--k-close", type=int, default=7)
    ap.add_argument("--k-open", type=int, default=3)
    ap.add_argument("--min-area", type=float, default=0.002,
                    help="Área mínima de la máscara (fracción del frame) para conservar el frame")
    ap.add_argument("--edge", type=int, default=6,
                    help="Descarta frames cuya silueta quede a <= edge px de cualquier borde del frame")
    ap.add_argument("--min-frames", type=int, default=15, help="Descarta secuencias más cortas")
    ap.add_argument("--no-full", action="store_true", help="No guardar máscaras a resolución original")
    ap.add_argument("--pkl", action="store_true", help="Guardar .pkl [T,H,W] para OpenGait")
    args = ap.parse_args()

    model = YOLO(args.model)
    seqs = discover_sequences(args.root)
    print(f"{len(seqs)} secuencias encontradas")

    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "skipped.txt", "a")

    for sid, cond, view, src in tqdm(seqs, desc="Secuencias"):
        rel = Path(sid) / cond / view
        dir_full = args.out / "sil_full" / rel
        dir_norm = args.out / "sil_norm" / rel
        if (dir_norm.exists() and any(dir_norm.iterdir())) and not args.pkl:
            continue  # reanudable

        prev_center = None
        norm_frames = []
        for chunk in batched(iter_frames(src), args.batch):
            names, imgs = zip(*chunk)
            results = model.predict(list(imgs), classes=[0], conf=args.conf, imgsz=args.imgsz,
                                    device=args.device, retina_masks=True, verbose=False)
            for name, img, res in zip(names, imgs, results):
                mask, prev_center = select_person(res, prev_center)
                if mask is None:
                    continue
                mask = clean_mask(mask, args.k_close, args.k_open)
                if mask.sum() / 255 < args.min_area * mask.size:
                    continue
                # Descarta frames donde la persona toca cualquier borde (entrando/saliendo de escena
                # o con cabeza/pies fuera de cuadro): esas siluetas quedarían truncadas
                ys = np.nonzero(mask.sum(1))[0]
                xs = np.nonzero(mask.sum(0))[0]
                H, W = mask.shape
                e = args.edge
                if ys[0] <= e or ys[-1] >= H - 1 - e or xs[0] <= e or xs[-1] >= W - 1 - e:
                    continue
                sil = normalize_sil(mask, args.h, args.w, args.margin)
                if sil is None:
                    continue
                if not args.no_full:
                    dir_full.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(dir_full / f"{name}.png"), mask)
                dir_norm.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dir_norm / f"{name}.png"), sil)
                norm_frames.append(sil)

        if len(norm_frames) < args.min_frames:
            log.write(f"{rel}\t{len(norm_frames)} frames\n")
            log.flush()
            continue
        if args.pkl:
            dir_pkl = args.out / "pkl" / rel
            dir_pkl.mkdir(parents=True, exist_ok=True)
            with open(dir_pkl / f"{view}.pkl", "wb") as f:
                pickle.dump(np.stack(norm_frames).astype(np.uint8), f)

    log.close()


if __name__ == "__main__":
    main()
