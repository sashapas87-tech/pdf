#!/usr/bin/env python3
"""
pdf_ocr.py — сканує та розпізнає PDF, DjVu, електронні книги та зображення,
зберігає всі ілюстрації та формули і складає новий PDF з текстовим шаром,
який можна виділяти, шукати, копіювати та редагувати.

Вхідні формати (див. input_formats.py): PDF, DjVu, EPUB, MOBI, FB2, FB2.ZIP,
XPS/OXPS, CBZ/ZIP зі сканами, JPG, PNG, TIFF, BMP, GIF, WEBP, JPEG 2000, PBM/PGM/PPM.
Зміст (закладки) переноситься у PDF. Якщо DjVu вже має прихований текстовий
шар, у режимі sandwich він використовується без повторного OCR.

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
  python pdf_ocr.py book.djvu --pages 1-20
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf
import pytesseract
from PIL import Image

import input_formats
from input_formats import HiddenText, InputError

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
    if abs(angle) < 0.1:          # 0.05° — це крок пошуку, а не справжній нахил
        return img, 0.0
    h, w = img.shape[:2]
    paper = tuple(int(v) for v in np.percentile(img.reshape(-1, 3), 90, axis=0))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
    return out, angle


def ocr_array(img: np.ndarray, lang: str, psm: int) -> OcrPage:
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
#  Обробка сторінок (виконується в паралельних процесах)
# --------------------------------------------------------------------------- #

MAX_RENDER_SIDE = 14000      # пікс.: захист від гігантських сторінок (плакати тощо)


@dataclass
class PagePlan:
    """Результат rebuild-обробки сторінки: що і де розмістити на новій сторінці."""
    width: int
    height: int
    dpi: float
    angle: float
    formula_lines: int
    images: list            # [(bbox у пікселях, байти зображення)]
    lines: list             # [(Line, [(Word, колір)])]

    @property
    def text(self) -> str:
        return "\n".join(" ".join(w.text for w, _ in words) for _, words in self.lines)


def _image_from(w: int, h: int, samples: bytes) -> np.ndarray:
    return np.frombuffer(samples, np.uint8).reshape(h, w, 3)


def job_sandwich(w: int, h: int, samples: bytes, lang: str, psm: int) -> OcrPage:
    return ocr_array(_image_from(w, h, samples), lang, psm)


def job_rebuild(w: int, h: int, samples: bytes, dpi: float, opts: dict) -> PagePlan:
    img = _image_from(w, h, samples)
    angle = 0.0
    if opts["deskew"]:
        img, angle = deskew(img)
    ocr = ocr_array(img, opts["lang"], opts["psm"])
    accepted, regions, nform = classify_page(
        img, ocr, int(dpi), opts["conf_line"], opts["conf_word"])

    # Ілюстрації та формули — вирізаємо з оригіналу (без розпізнаного тексту)
    clean = whiten_background(img)
    pad = max(1, int(dpi) // 150)
    residual = clean.copy()
    for _, wd in accepted:
        x0, y0, x1, y1 = wd.bbox
        residual[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 255
    images = []
    m = max(2, int(dpi) // 100)
    for (x0, y0, x1, y1) in regions:
        x0, y0 = max(0, x0 - m), max(0, y0 - m)
        x1, y1 = min(w, x1 + m), min(h, y1 + m)
        images.append(((x0, y0, x1, y1),
                       encode_crop(residual[y0:y1, x0:x1], opts["jpeg_quality"])))

    # Справжній текст: слова по рядках, з кольором з оригіналу
    lines: list = []
    index: dict[int, int] = {}
    for line, wd in accepted:
        k = index.setdefault(id(line), len(lines))
        if k == len(lines):
            lines.append((line, []))
        lines[k][1].append((wd, word_color(img, wd)))
    return PagePlan(w, h, dpi, angle, nform, images, lines)


# --------------------------------------------------------------------------- #
#  Основний конвеєр
# --------------------------------------------------------------------------- #

class InlineExecutor:
    """Замінник пулу процесів для --jobs 1: виконує завдання одразу."""

    def submit(self, fn, *args):
        fut: Future = Future()
        try:
            fut.set_result(fn(*args))
        except Exception as e:
            fut.set_exception(e)
        return fut

    def shutdown(self, wait: bool = True, cancel_futures: bool = False):
        pass


def text_state(page: pymupdf.Page) -> str:
    """'visible' — є звичайний текст; 'hidden' — лише невидимий (старий OCR); 'none'."""
    visible = hidden = 0
    try:
        for span in page.get_texttrace():
            n = sum(1 for c in span["chars"] if c[0] > 32)
            if span.get("type") == 3 or span.get("opacity", 1) == 0:
                hidden += n
            else:
                visible += n
    except Exception:
        visible = len(page.get_text().strip())
    if visible > 20:
        return "visible"
    return "hidden" if visible + hidden > 20 else "none"


def render_for_ocr(page: pymupdf.Page, dpi: int):
    side = max(page.rect.width, page.rect.height) * dpi / 72
    eff = dpi * min(1.0, MAX_RENDER_SIDE / side) if side else dpi
    pix = page.get_pixmap(matrix=pymupdf.Matrix(eff / 72, eff / 72),
                          colorspace=pymupdf.csRGB, alpha=False)
    return pix.width, pix.height, pix.samples, eff


def hidden_to_ocr(ht: HiddenText) -> OcrPage:
    """Наявний текстовий шар (DjVu) → структура OCR для невидимого шару."""
    lines = []
    for lb, words in ht.lines:
        h = max(1, lb[3] - lb[1])
        # bbox рядка зазвичай включає виносні елементи (р, у, ф) → базова лінія трохи вище низу
        lines.append(Line(bbox=lb, baseline=(0.0, -0.2 * h), x_size=float(h),
                          words=[Word(t, wb, 100.0) for t, wb in words]))
    return OcrPage(ht.width, ht.height, lines)


def add_invisible_text(page: pymupdf.Page, ocr: OcrPage, font, fontname, font_path) -> int:
    if not ocr.lines:
        return 0
    page.insert_font(fontname=fontname, fontfile=font_path)
    sc = page.rect.width / ocr.width           # пікселі → координати сторінки
    n = 0
    for line in ocr.lines:
        for k, w in enumerate(line.words):
            put_word(page, font, fontname, line, w, sc, render_mode=3,
                     last=k == len(line.words) - 1)
            n += 1
    return n


def compose_rebuild_page(out: pymupdf.Document, plan: PagePlan, font, fontname, font_path):
    scale = 72.0 / plan.dpi
    page = out.new_page(width=plan.width * scale, height=plan.height * scale)
    page.insert_font(fontname=fontname, fontfile=font_path)
    for (x0, y0, x1, y1), data in plan.images:
        page.insert_image(pymupdf.Rect(x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                          stream=data)
    n = 0
    for line, words in plan.lines:
        for k, (w, color) in enumerate(words):
            put_word(page, font, fontname, line, w, scale, render_mode=0,
                     color=color, last=k == len(words) - 1)
            n += 1
    return n


class Status:
    """Рядок стану, що перезаписується (\r). Без ANSI-кодів: працює і в старій консолі
    Windows; якщо вивід перенаправлено у файл, проміжні рядки не друкуються."""

    def __init__(self):
        self.width = 0
        self.tty = sys.stdout.isatty()

    def show(self, msg: str):
        if self.tty:
            line = "  " + msg
            print("\r" + line.ljust(self.width), end="", flush=True)
            self.width = len(line)

    def done(self, msg: str | None = None):
        """Завершує рядок стану; msg (якщо є) лишається на екрані."""
        if self.tty and self.width:
            print("\r" + " " * self.width + "\r", end="")
        self.width = 0
        if msg is not None:
            print("  " + msg, flush=True)


def fmt_time(sec: float) -> str:
    sec = int(sec)
    if sec < 60:
        return f"{sec} с"
    if sec < 3600:
        return f"{sec // 60} хв {sec % 60:02d} с"
    return f"{sec // 3600} год {sec % 3600 // 60:02d} хв"


def main():
    ap = argparse.ArgumentParser(
        description="OCR для PDF, DjVu, електронних книг і зображень: зберігає ілюстрації "
                    "та формули, додає редагований текстовий шар.")
    ap.add_argument("input", help="вхідний файл: " + input_formats.SUPPORTED_TEXT)
    ap.add_argument("-o", "--output", help="вихідний PDF (за замовч. <ім'я>_ocr.pdf)")
    ap.add_argument("-m", "--mode", choices=["sandwich", "rebuild"], default="sandwich",
                    help="sandwich — оригінал + невидимий текст; rebuild — справжній текст + "
                         "ілюстрації/формули як зображення (за замовч. sandwich)")
    ap.add_argument("-l", "--lang", default="ukr+eng",
                    help="мови Tesseract, напр. ukr+eng, ukr+rus+eng (за замовч. ukr+eng)")
    ap.add_argument("--dpi", type=int, default=300,
                    help="роздільність растеризації для OCR; кольорові сторінки DjVu "
                         "також зменшуються до неї (300)")
    ap.add_argument("--psm", type=int, default=3, help="режим сегментації Tesseract (3)")
    ap.add_argument("--pages", help="сторінки, напр. 1-3,7 або 10- (до кінця)")
    ap.add_argument("--force", action="store_true",
                    help="розпізнати заново й сторінки, що вже мають текст "
                         "(у т.ч. прихований текстовий шар DjVu)")
    ap.add_argument("--font", help="TTF-шрифт для тексту (за замовч. DejaVu Serif)")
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
    args.jobs = max(1, args.jobs)
    sandwich = args.mode == "sandwich"

    if not os.path.isfile(args.input):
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
    if os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("Вихідний файл збігається з вхідним — вкажіть інший через -o")
    font_path, font = load_font(args.font)
    t0 = time.time()

    status = Status()

    # 1. Читання вхідного файлу (будь-який формат → PDF)
    try:
        loaded = input_formats.load(args.input, pages=args.pages, dpi=args.dpi,
                                    jpeg_quality=args.jpeg_quality, jobs=args.jobs,
                                    progress=status.show)
    except InputError as e:
        status.done()
        sys.exit(str(e))
    src = loaded.doc
    n = src.page_count
    info = f"Формат: {loaded.kind}, сторінок: {n}"
    if loaded.toc:
        info += f", закладок: {len(loaded.toc)}"
    if loaded.hidden_text:
        info += f", прихований текст на {len(loaded.hidden_text)} стор."
    status.done(info)
    for note in loaded.notes:
        print(f"  ! {note}")

    # 2. Що робити з кожною сторінкою
    actions = []
    for i in range(n):
        state = text_state(src[i])
        if not args.force and (state == "visible" or (sandwich and state == "hidden")):
            actions.append("keep")             # уже має текстовий шар
        elif sandwich and not args.force and i in loaded.hidden_text:
            actions.append("hidden")           # прихований текст DjVu — без OCR
        else:
            actions.append("ocr")
    n_ocr = actions.count("ocr")
    # Шрифти оригіналу не чіпаємо: субсетуємо лише якщо інших шрифтів немає
    out_pages = range(n) if sandwich else [i for i in range(n) if actions[i] == "keep"]
    had_fonts = any(src[i].get_fonts() for i in out_pages)

    # 3. OCR і складання PDF: сторінки йдуть потоком, у пам'яті — лише кілька
    out = src if sandwich else pymupdf.open()
    fontname = "OCRFont"
    txt_pages = [""] * n
    stats = dict(words=0, images=0, formula_lines=0, keep=0, hidden=0, deskewed=0)
    failed: list[str] = []
    max_angle = 0.0
    opts = dict(lang=args.lang, psm=args.psm, conf_line=args.conf_line,
                conf_word=args.conf_word, deskew=not args.no_deskew,
                jpeg_quality=args.jpeg_quality)
    if args.jobs > 1 and n_ocr > 1:
        os.environ["OMP_THREAD_LIMIT"] = "1"
        ex = ProcessPoolExecutor(max_workers=min(args.jobs, n_ocr))
    else:
        ex = InlineExecutor()

    def submit(i: int) -> Future:
        try:
            page = src[i]
            if sandwich and page.rotation:
                page.remove_rotation()
            w, h, samples, dpi = render_for_ocr(page, args.dpi)
            if sandwich:
                return ex.submit(job_sandwich, w, h, samples, args.lang, args.psm)
            return ex.submit(job_rebuild, w, h, samples, dpi, opts)
        except Exception as e:                  # пошкоджена сторінка: обробимо як невдалу
            fut: Future = Future()
            fut.set_exception(e)
            return fut

    pending: deque = deque()
    nxt = done_ocr = 0
    t_ocr = time.time()
    try:
        while nxt < n or pending:
            while nxt < n and len(pending) < 2 * args.jobs + 1:
                pending.append((nxt, submit(nxt) if actions[nxt] == "ocr" else None))
                nxt += 1
            i, fut = pending.popleft()
            action = actions[i]
            if action == "keep":
                if not sandwich:
                    out.insert_pdf(src, from_page=i, to_page=i)
                txt_pages[i] = src[i].get_text()
                stats["keep"] += 1
            elif action == "hidden":
                ocr = hidden_to_ocr(loaded.hidden_text[i])
                stats["words"] += add_invisible_text(src[i], ocr, font, fontname, font_path)
                txt_pages[i] = "\n".join(line.text for line in ocr.lines)
                stats["hidden"] += 1
            else:
                try:
                    res = fut.result()
                except Exception as e:          # одна сторінка не зупиняє всю книгу
                    failed.append(f"стор. {loaded.page_numbers[i]}: {type(e).__name__}: {e}")
                    if not sandwich:
                        out.insert_pdf(src, from_page=i, to_page=i)
                    done_ocr += 1
                    continue
                if sandwich:
                    stats["words"] += add_invisible_text(src[i], res, font, fontname, font_path)
                    txt_pages[i] = "\n".join(line.text for line in res.lines)
                else:
                    stats["words"] += compose_rebuild_page(out, res, font, fontname, font_path)
                    stats["images"] += len(res.images)
                    stats["formula_lines"] += res.formula_lines
                    if res.angle:
                        stats["deskewed"] += 1
                        max_angle = max(max_angle, abs(res.angle))
                    txt_pages[i] = res.text
                done_ocr += 1
            msg = f"стор. {i + 1}/{n}"
            if n_ocr and done_ocr:
                rate = (time.time() - t_ocr) / done_ocr
                msg += f" · OCR {done_ocr}/{n_ocr}, {rate:.1f} с/стор."
                if done_ocr < n_ocr:
                    msg += f", залишилось ≈ {fmt_time(rate * (n_ocr - done_ocr))}"
            status.show(msg)
    except KeyboardInterrupt:
        status.done("Перервано.")
        ex.shutdown(wait=False, cancel_futures=True)
        sys.exit(130)
    ex.shutdown()
    status.done()

    # 4. Зміст, метадані, збереження
    if not sandwich:
        if loaded.toc:
            out.set_toc(loaded.toc)
        md = {k: v for k, v in (src.metadata or {}).items()
              if k in ("title", "author", "subject", "keywords") and v}
        if md:
            out.set_metadata(md)
    if not had_fonts:
        out.subset_fonts()
    out.save(out_path, garbage=4, deflate=True)

    print(f"Готово: {out_path}  ({n} стор., {fmt_time(time.time() - t0)})")
    print(f"  слів у текстовому шарі: {stats['words']}")
    if stats["hidden"]:
        print(f"  використано наявний текстовий шар DjVu: {stats['hidden']} стор. "
              f"(--force — розпізнати заново)")
    if stats["keep"]:
        print(f"  сторінок, що вже мали текст (лишено без змін): {stats['keep']} (див. --force)")
    if not sandwich:
        print(f"  ілюстрацій/формул збережено як зображення: {stats['images']} "
              f"(рядків-формул: {stats['formula_lines']})")
        if stats["deskewed"]:
            print(f"  вирівняно нахил: {stats['deskewed']} стор. (до {max_angle:.2f}°)")
    if loaded.toc:
        print(f"  закладок (зміст): {len(loaded.toc)}")
    if failed:
        print(f"  ! не вдалося розпізнати {len(failed)} стор. (лишено без OCR):")
        for f in failed[:10]:
            print(f"      {f}")
    if args.txt:
        txt_path = os.path.splitext(out_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n\n\f".join(txt_pages))
        print(f"  текст: {txt_path}")


if __name__ == "__main__":
    main()
