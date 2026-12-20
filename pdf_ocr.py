#!/usr/bin/env python3
"""
pdf_ocr.py — сканує та розпізнає PDF (або зображення), зберігає всі ілюстрації
та формули і складає новий PDF з текстовим шаром, який можна виділяти,
шукати, копіювати та редагувати.

Два режими:

  sandwich (за замовчуванням)
      Оригінальна сторінка лишається без змін (усі ілюстрації, формули,
      векторна графіка — піксель у піксель), а поверх неї кладеться
      невидимий текстовий шар, точно вирівняний по словах.
      Результат: вигляд як в оригіналі + повнотекстовий пошук/копіювання.

  rebuild
      Сторінка складається наново: розпізнаний текст стає справжнім
      видимим текстом (шрифт з підтримкою кирилиці) — його можна редагувати
      у PDF-редакторах (Acrobat, PDF-XChange, Foxit, LibreOffice Draw...).
      Ілюстрації, фотографії, таблиці-рамки, формули (у т.ч. вбудовані в рядок)
      і все, що не вдалося надійно розпізнати як текст, вирізаються з
      оригіналу та вставляються як зображення на ті самі місця —
      тож нічого не губиться.

Приклади:
  python pdf_ocr.py scan.pdf
  python pdf_ocr.py scan.pdf -o result.pdf --mode rebuild --lang ukr+eng --txt
  python pdf_ocr.py photo.jpg --mode rebuild
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf
import pytesseract
from PIL import Image

# --------------------------------------------------------------------------- #
#  Налаштування
# --------------------------------------------------------------------------- #

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

# Символи, характерні для формул (дефіс і дужки не включені — вони часті у тексті)
MATH_CHARS = set("=±×÷^_≤≥≠≈≡∑∏∫∮√∞∂∇∆∈∉⊂⊃∪∩∀∃→←↔⇒⇔{}|~·°′″"
                 "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ")


@dataclass
class Word:
    text: str
    bbox: tuple[int, int, int, int]      # x0, y0, x1, y1 у пікселях
    conf: float


@dataclass
class Line:
    bbox: tuple[int, int, int, int]
    baseline: tuple[float, float]        # нахил, зсув (як у hOCR)
    x_size: float                        # висота шрифту в пікселях
    angle: float = 0.0                   # textangle (вертикальний текст ≠ 0)
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class OcrPage:
    width: int
    height: int
    lines: list[Line]


# --------------------------------------------------------------------------- #
#  OCR (Tesseract → hOCR)
# --------------------------------------------------------------------------- #

_TITLE_RE = re.compile(r"(\w+)\s+([^;]+)")


def _title_props(title: str) -> dict[str, list[str]]:
    props = {}
    for part in title.split(";"):
        m = _TITLE_RE.match(part.strip())
        if m:
            props[m.group(1)] = m.group(2).split()
    return props


def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    """Сіре зображення з вирівняним фоном — помітно покращує розпізнавання сканів."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # Нерівномірне освітлення: ділимо на розмитий фон
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    norm = cv2.divide(gray, bg, scale=255)
    return norm


def estimate_skew(img: np.ndarray, max_angle: float = 5.0) -> float:
    """Кут нахилу скану (градуси) методом проекційного профілю."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    f = 1000 / max(gray.shape)
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    c = (w / 2, h / 2)

    def score(a):
        r = cv2.warpAffine(bw, cv2.getRotationMatrix2D(c, a, 1), (w, h), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(prof) ** 2))

    best = max(np.arange(-max_angle, max_angle + 1e-9, 0.5), key=score)
    best = max(np.arange(best - 0.5, best + 0.5 + 1e-9, 0.05), key=score)
    return float(best)


def deskew(img: np.ndarray) -> tuple[np.ndarray, float]:
    angle = estimate_skew(img)
    if abs(angle) < 0.05:
        return img, 0.0
    h, w = img.shape[:2]
    paper = tuple(int(v) for v in np.percentile(img.reshape(-1, 3), 90, axis=0))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
    return out, angle


def ocr_image(png_bytes: bytes, lang: str, psm: int) -> OcrPage:
    img = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
    prep = preprocess_for_ocr(img)
    hocr = pytesseract.image_to_pdf_or_hocr(
        Image.fromarray(prep), lang=lang, extension="hocr",
        config=f"--psm {psm} -c hocr_char_boxes=0",
    )
    return parse_hocr(hocr, img.shape[1], img.shape[0])


def parse_hocr(hocr: bytes, width: int, height: int) -> OcrPage:
    # Прибираємо простори імен, щоб спростити пошук
    text = re.sub(rb'\sxmlns="[^"]+"', b"", hocr, count=1)
    root = ET.fromstring(text)
    lines: list[Line] = []
    line_classes = {"ocr_line", "ocr_caption", "ocr_textfloat", "ocr_header"}
    for el in root.iter("span"):
        if el.get("class") not in line_classes:
            continue
        p = _title_props(el.get("title", ""))
        bbox = tuple(int(v) for v in p["bbox"])
        baseline = tuple(float(v) for v in p.get("baseline", ["0", "0"]))
        x_size = float(p.get("x_size", [bbox[3] - bbox[1]])[0])
        line = Line(bbox=bbox, baseline=baseline, x_size=x_size,
                    angle=float(p.get("textangle", ["0"])[0]))
        for w in el.iter("span"):
            if w.get("class") != "ocrx_word":
                continue
            wt = "".join(w.itertext()).strip()
            if not wt:
                continue
            wp = _title_props(w.get("title", ""))
            line.words.append(Word(
                text=wt,
                bbox=tuple(int(v) for v in wp["bbox"]),
                conf=float(wp.get("x_wconf", ["0"])[0]),
            ))
        if line.words:
            lines.append(line)
    return OcrPage(width, height, lines)


# --------------------------------------------------------------------------- #
#  Класифікація: текст / формула / ілюстрація
# --------------------------------------------------------------------------- #

def is_formula_line(line: Line, conf_line: float) -> bool:
    txt = line.text
    chars = [c for c in txt if not c.isspace()]
    if not chars or line.angle:
        return True
    mean_conf = sum(w.conf for w in line.words) / len(line.words)
    math_ratio = sum(c in MATH_CHARS for c in chars) / len(chars)
    long_words = sum(1 for w in line.words
                     if len(w.text) >= 3 and sum(ch.isalpha() for ch in w.text) >= 0.8 * len(w.text))
    word_ratio = long_words / len(line.words)
    if mean_conf < conf_line:
        return True
    # окремі 1–2 символи (індекси, межі сум, стрілки) — ненадійні, лишаємо зображенням
    if len(chars) <= 2 and not "".join(chars).isdigit():
        return True
    if math_ratio > 0.08:
        return True
    if "=" in txt and word_ratio < 0.5:
        return True
    # Рядок з одних цифр/символів без слів (напр. "2 x + 3") — ймовірно формула
    if len(line.words) >= 2 and long_words == 0 and \
            sum(c.isalpha() for c in chars) < 0.5 * len(chars) and not txt.replace(" ", "").isdigit():
        return True
    return False


def is_formula_word(w: Word, conf_word: float) -> bool:
    if w.conf < conf_word:
        return True
    chars = [c for c in w.text if not c.isspace()]
    return sum(c in MATH_CHARS for c in chars) / max(1, len(chars)) > 0.3


def ink_mask(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(max(otsu, 120), 225)
    dark = gray < thr
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    colored = (hsv[..., 1] > 60) & (hsv[..., 2] < 245)
    return ((dark | colored).astype(np.uint8)) * 255


def whiten_background(img: np.ndarray) -> np.ndarray:
    """Робить тло скану білим (сірий папір → білий), не чіпаючи вміст."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    paper = float(np.percentile(gray, 90))
    paper = max(paper, 128.0)
    out = np.clip(img.astype(np.float32) * (255.0 / (paper - 8)), 0, 255)
    return out.astype(np.uint8)


def find_regions(mask: np.ndarray, dpi: int) -> list[tuple[int, int, int, int]]:
    """Зливає «залишкове чорнило» у прямокутні області (ілюстрації/формули)."""
    k = max(3, int(dpi / 300 * 18))
    merged = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    min_side = max(4, int(dpi / 300 * 10))
    raw_ink = mask > 0
    regions = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        # повертаємо прямокутник до реальних меж (без розширення)
        sub = raw_ink[y:y + h, x:x + w]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            continue
        x0, x1 = x + xs.min(), x + xs.max() + 1
        y0, y1 = y + ys.min(), y + ys.max() + 1
        ink = len(xs)
        # відкидаємо пил/крапки скану
        if (x1 - x0) < min_side and (y1 - y0) < min_side and ink < min_side * min_side:
            continue
        regions.append((int(x0), int(y0), int(x1), int(y1)))
    return merge_overlapping(regions)


def merge_overlapping(rects):
    rects = list(rects)
    changed = True
    while changed:
        changed = False
        out = []
        while rects:
            a = rects.pop()
            i = 0
            while i < len(rects):
                b = rects[i]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    a = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    rects.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(a)
        rects = out
    return rects


def classify_page(img: np.ndarray, ocr: OcrPage, dpi: int,
                  conf_line: float, conf_word: float):
    """Повертає (слова-текст з рядками, області-зображення, кількість формул)."""
    accepted: list[tuple[Line, Word]] = []
    formula_lines = 0
    for line in ocr.lines:
        if is_formula_line(line, conf_line):
            formula_lines += 1
            continue
        for w in line.words:
            if not is_formula_word(w, conf_word):
                accepted.append((line, w))

    mask = ink_mask(img)
    pad = max(1, dpi // 150)

    def erase(m, words):
        m = m.copy()
        for _, w in words:
            x0, y0, x1, y1 = w.bbox
            m[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 0
        return m

    # Слова всередині великих ілюстрацій (підписи на графіках тощо)
    # лишаємо частиною ілюстрації, щоб не зламати малюнок.
    page_area = img.shape[0] * img.shape[1]
    figs = [r for r in find_regions(erase(mask, accepted), dpi)
            if (r[2] - r[0]) * (r[3] - r[1]) > 0.02 * page_area]
    if figs:
        # поле навколо ілюстрації: підписи осей, легенди, номери поділок
        mx = int(0.04 * img.shape[1])
        my = int(0.012 * img.shape[0])

        def inside(w):
            cx = (w.bbox[0] + w.bbox[2]) / 2
            cy = (w.bbox[1] + w.bbox[3]) / 2
            return any(f[0] - mx <= cx <= f[2] + mx and f[1] - my <= cy <= f[3] + my
                       for f in figs)
        accepted = [(l, w) for l, w in accepted if not inside(w)]

    regions = find_regions(erase(mask, accepted), dpi)
    return accepted, regions, formula_lines


# --------------------------------------------------------------------------- #
#  Побудова PDF
# --------------------------------------------------------------------------- #

def load_font(path: str | None) -> tuple[str, pymupdf.Font]:
    if path:
        return path, pymupdf.Font(fontfile=path)
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p, pymupdf.Font(fontfile=p)
    sys.exit("Не знайдено шрифту з кирилицею. Вкажіть --font шлях/до/шрифту.ttf")


def word_baseline_y(line: Line, w: Word) -> float:
    slope, off = line.baseline
    return line.bbox[3] + slope * ((w.bbox[0] + w.bbox[2]) / 2 - line.bbox[0]) + off


def put_word(page: pymupdf.Page, font: pymupdf.Font, fontname: str, line: Line, w: Word,
             scale: float, render_mode: int, color=(0, 0, 0), last: bool = False):
    """Кладе слово так, щоб воно точно займало свій bbox (горизонтальне масштабування)."""
    fs_px = max(line.x_size * 0.78, (w.bbox[3] - w.bbox[1]) * 0.6, 4)
    fs = fs_px * scale
    target_w = (w.bbox[2] - w.bbox[0]) * scale
    natural_w = font.text_length(w.text, fontsize=fs)
    if natural_w <= 0:
        return
    sx = min(max(target_w / natural_w, 0.4), 2.5)
    pt = pymupdf.Point(w.bbox[0] * scale, word_baseline_y(line, w) * scale)
    # пробіл у кінці слова → при копіюванні/редагуванні слова не злипаються
    text = w.text if last else w.text + " "
    page.insert_text(pt, text, fontsize=fs, fontname=fontname, color=color,
                     render_mode=render_mode, morph=(pt, pymupdf.Matrix(sx, 1)))


def word_color(img: np.ndarray, w: Word):
    x0, y0, x1, y1 = w.bbox
    crop = img[y0:y1, x0:x1].reshape(-1, 3)
    if crop.size == 0:
        return (0, 0, 0)
    lum = crop.mean(axis=1)
    dark = crop[lum < np.percentile(lum, 25) + 1]
    c = np.median(dark, axis=0) / 255.0
    if c.max() - c.min() < 0.15:      # майже сірий → чорний
        return (0, 0, 0)
    return tuple(float(v) for v in c)


def encode_crop(crop: np.ndarray, jpeg_quality: int) -> bytes:
    is_gray = int(np.abs(crop.astype(int) - crop.mean(axis=2, keepdims=True)).max()) < 18
    pil = Image.fromarray(crop).convert("L") if is_gray else Image.fromarray(crop)
    g = np.asarray(pil.convert("L"))
    midtones = np.mean((g > 60) & (g < 200))
    buf = io.BytesIO()
    if midtones > 0.15 and crop.shape[0] * crop.shape[1] > 40_000:
        pil.save(buf, "JPEG", quality=jpeg_quality, optimize=True)   # фото
    else:
        pil.save(buf, "PNG", optimize=True)                            # штрихова графіка/формули
    return buf.getvalue()


# --------------------------------------------------------------------------- #
#  Основний конвеєр
# --------------------------------------------------------------------------- #

def open_input(path: str, default_dpi: int) -> pymupdf.Document:
    doc = pymupdf.open(path)
    if doc.is_pdf:
        return doc
    # Зображення (jpg/png/tiff, у т.ч. багатосторінковий tiff):
    # розмір сторінки — за DPI з файлу, або default_dpi, якщо його немає
    out = pymupdf.open()
    with Image.open(path) as im:
        for n in range(getattr(im, "n_frames", 1)):
            im.seek(n)
            dpi = im.info.get("dpi", (0, 0))[0] or default_dpi
            if dpi < 50:
                dpi = default_dpi
            w, h = im.size
            if im.format == "JPEG":              # JPEG вставляємо як є, без перекодування
                with open(path, "rb") as f:
                    data = f.read()
            else:
                buf = io.BytesIO()
                im.convert("RGB").save(buf, "PNG")
                data = buf.getvalue()
            page = out.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
            page.insert_image(page.rect, stream=data)
    return out


def render_page(page: pymupdf.Page, dpi: int) -> tuple[bytes, np.ndarray]:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
    return pix.tobytes("png"), arr


def parse_pages(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a) - 1, min(int(b), n)))
        else:
            out.append(int(part) - 1)
    return [p for p in out if 0 <= p < n]


def _ocr_worker(args):
    idx, png, lang, psm = args
    return idx, ocr_image(png, lang, psm)


def main():
    ap = argparse.ArgumentParser(
        description="OCR для PDF: зберігає ілюстрації та формули, додає редагований текстовий шар.")
    ap.add_argument("input", help="вхідний PDF або зображення (jpg/png/tiff)")
    ap.add_argument("-o", "--output", help="вихідний PDF (за замовч. <ім'я>_ocr.pdf)")
    ap.add_argument("-m", "--mode", choices=["sandwich", "rebuild"], default="sandwich",
                    help="sandwich — оригінал + невидимий текст; rebuild — справжній текст + "
                         "ілюстрації/формули як зображення (за замовч. sandwich)")
    ap.add_argument("-l", "--lang", default="ukr+eng",
                    help="мови Tesseract, напр. ukr+eng, ukr+rus+eng (за замовч. ukr+eng)")
    ap.add_argument("--dpi", type=int, default=300, help="роздільність растеризації (300)")
    ap.add_argument("--psm", type=int, default=3, help="режим сегментації Tesseract (3)")
    ap.add_argument("--pages", help="сторінки, напр. 1-3,7")
    ap.add_argument("--force", action="store_true",
                    help="(sandwich) розпізнавати й сторінки, що вже мають текст")
    ap.add_argument("--font", help="TTF-шрифт для тексту (за замовч. DejaVu Sans)")
    ap.add_argument("--conf-line", type=float, default=55,
                    help="(rebuild) мін. середня впевненість рядка, нижче — рядок лишається зображенням")
    ap.add_argument("--conf-word", type=float, default=35,
                    help="(rebuild) мін. впевненість слова, нижче — слово лишається зображенням")
    ap.add_argument("--no-deskew", action="store_true",
                    help="(rebuild) не вирівнювати нахил сторінки")
    ap.add_argument("--jpeg-quality", type=int, default=88)
    ap.add_argument("--txt", action="store_true", help="також зберегти розпізнаний текст у .txt")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="кількість паралельних процесів OCR")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"Файл не знайдено: {args.input}")
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        sys.exit("Tesseract не встановлено. Див. README.md")
    missing = set(args.lang.split("+")) - set(pytesseract.get_languages(config=""))
    if missing:
        sys.exit(f"Немає мовних пакетів Tesseract: {', '.join(missing)} "
                 f"(apt install tesseract-ocr-<мова>)")

    out_path = args.output or os.path.splitext(args.input)[0] + "_ocr.pdf"
    font_path, font = load_font(args.font)
    src = open_input(args.input, args.dpi)
    page_ids = parse_pages(args.pages, src.page_count)
    scale = 72.0 / args.dpi
    t0 = time.time()

    # 1. Рендеринг сторінок
    rendered: dict[int, tuple[bytes, np.ndarray]] = {}
    jobs = []
    skipped = set()
    for i in page_ids:
        page = src[i]
        if args.mode == "sandwich" and not args.force and len(page.get_text().strip()) > 20:
            skipped.add(i)
            continue
        if args.mode == "sandwich" and page.rotation:
            page.remove_rotation()
        png, arr = render_page(page, args.dpi)
        if args.mode == "rebuild" and not args.no_deskew:
            arr, ang = deskew(arr)
            if ang:
                print(f"  стор. {i + 1}: вирівняно нахил {ang:+.2f}°")
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, "PNG")
                png = buf.getvalue()
        rendered[i] = (png, arr)
        jobs.append((i, png, args.lang, args.psm))

    # 2. OCR (паралельно)
    results: dict[int, OcrPage] = {}
    if args.jobs > 1 and len(jobs) > 1:
        os.environ["OMP_THREAD_LIMIT"] = "1"
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for n, (idx, res) in enumerate(ex.map(_ocr_worker, jobs), 1):
                results[idx] = res
                print(f"  OCR {n}/{len(jobs)}", end="\r", flush=True)
    else:
        for n, job in enumerate(jobs, 1):
            idx, res = _ocr_worker(job)
            results[idx] = res
            print(f"  OCR {n}/{len(jobs)}", end="\r", flush=True)
    print()

    # 3. Складання PDF
    fontname = "OCRFont"
    txt_pages: list[str] = []
    stats = {"words": 0, "images": 0, "formula_lines": 0}

    if args.mode == "sandwich":
        out = src
        if args.pages:
            out.select(page_ids)
            page_map = {old: new for new, old in enumerate(page_ids)}
        else:
            page_map = {i: i for i in page_ids}
        for i in page_ids:
            page = out[page_map[i]]
            if i in skipped:
                txt_pages.append(page.get_text())
                continue
            ocr = results[i]
            page.insert_font(fontname=fontname, fontfile=font_path)
            # масштаб: пікселі рендера → координати сторінки
            sc_x = page.rect.width / ocr.width
            for line in ocr.lines:
                for k, w in enumerate(line.words):
                    put_word(page, font, fontname, line, w, sc_x, render_mode=3,
                             last=k == len(line.words) - 1)
                    stats["words"] += 1
            txt_pages.append("\n".join(l.text for l in ocr.lines))
    else:
        out = pymupdf.open()
        for i in page_ids:
            _, arr = rendered[i]
            ocr = results[i]
            accepted, regions, nform = classify_page(
                arr, ocr, args.dpi, args.conf_line, args.conf_word)
            stats["formula_lines"] += nform
            h, w_ = arr.shape[:2]
            page = out.new_page(width=w_ * scale, height=h * scale)
            page.insert_font(fontname=fontname, fontfile=font_path)

            # 3a. Ілюстрації та формули — вирізаємо з оригіналу (без розпізнаного тексту)
            clean = whiten_background(arr)
            pad = max(1, args.dpi // 150)
            residual = clean.copy()
            for _, w in accepted:
                x0, y0, x1, y1 = w.bbox
                residual[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 255
            for (x0, y0, x1, y1) in regions:
                m = max(2, args.dpi // 100)
                x0, y0 = max(0, x0 - m), max(0, y0 - m)
                x1, y1 = min(w_, x1 + m), min(h, y1 + m)
                crop = residual[y0:y1, x0:x1]
                rect = pymupdf.Rect(x0 * scale, y0 * scale, x1 * scale, y1 * scale)
                page.insert_image(rect, stream=encode_crop(crop, args.jpeg_quality))
                stats["images"] += 1

            # 3b. Справжній текст
            by_line: dict[int, list[Word]] = {}
            lines_ref: dict[int, Line] = {}
            for line, w in accepted:
                by_line.setdefault(id(line), []).append(w)
                lines_ref[id(line)] = line
            page_text = []
            for lid, words in by_line.items():
                line = lines_ref[lid]
                for k, w in enumerate(words):
                    put_word(page, font, fontname, line, w, scale, render_mode=0,
                             color=word_color(arr, w), last=k == len(words) - 1)
                    stats["words"] += 1
                page_text.append(" ".join(w.text for w in words))
            txt_pages.append("\n".join(page_text))

    out.subset_fonts()
    out.save(out_path, garbage=4, deflate=True)
    print(f"Готово: {out_path}  ({len(page_ids)} стор., {time.time() - t0:.1f} с)")
    print(f"  слів у текстовому шарі: {stats['words']}")
    if skipped:
        print(f"  пропущено сторінок з наявним текстом: {len(skipped)} (див. --force)")
    if args.mode == "rebuild":
        print(f"  ілюстрацій/формул збережено як зображення: {stats['images']} "
              f"(рядків-формул: {stats['formula_lines']})")
    if args.txt:
        txt_path = os.path.splitext(out_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n\n\f".join(txt_pages))
        print(f"  текст: {txt_path}")


if __name__ == "__main__":
    main()
