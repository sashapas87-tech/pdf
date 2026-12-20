"""
input_formats.py — читання вхідних файлів різних форматів для pdf_ocr.py.

Будь-який підтримуваний файл перетворюється на PDF-документ PyMuPDF, з яким
далі працює OCR. Зберігаються сторінки, зміст (закладки), метадані, а для
DjVu — ще й прихований текстовий шар, якщо він є.

  PDF                         як є
  DjVu (.djvu, .djv)          через DjVuLibre (ddjvu, djvused): чорно-білі
                              сторінки — 1-бітні (CCITT G4), кольорові — JPEG
  EPUB, MOBI/PRC, FB2, XPS    через PyMuPDF; текст лишається текстом
  FB2.ZIP, ZIP                FB2 в архіві або архів зі сканами сторінок
  CBZ                         комікси/скани: зображення в природному порядку
  Зображення                  JPG, PNG, TIFF (багатосторінкові), BMP, GIF,
                              WEBP, JPEG 2000, PBM/PGM/PPM
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pymupdf
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 1_000_000_000  # великі скани (A0 при 600 dpi) — звичайні сторінки

IMAGE_EXTS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".tif", ".tiff", ".bmp", ".gif",
              ".webp", ".jp2", ".j2k", ".jpx", ".pbm", ".pgm", ".ppm", ".pnm"}
DJVU_EXTS = {".djvu", ".djv"}
MUPDF_TYPES = {".epub": "epub", ".mobi": "mobi", ".prc": "mobi", ".fb2": "fb2",
               ".xps": "xps", ".oxps": "xps"}
ARCHIVE_EXTS = {".zip", ".cbz"}

SUPPORTED_TEXT = ("PDF, DjVu, EPUB, MOBI, FB2, FB2.ZIP, XPS/OXPS, CBZ/ZIP зі сканами, "
                  "JPG, PNG, TIFF, BMP, GIF, WEBP, JPEG 2000, PBM/PGM/PPM")


class InputError(Exception):
    """Файл не вдалося прочитати; текст повідомлення — для користувача."""


@dataclass
class HiddenText:
    """Наявний текстовий шар сторінки (у пікселях сторінки, початок — зверху зліва)."""
    width: int
    height: int
    # [(bbox рядка, [(слово, bbox слова), ...]), ...]
    lines: list[tuple[tuple[int, int, int, int], list[tuple[str, tuple[int, int, int, int]]]]]


@dataclass
class LoadedInput:
    doc: pymupdf.Document              # PDF лише з вибраними сторінками
    kind: str                          # назва формату для повідомлень
    page_numbers: list[int]            # номер кожної сторінки doc в оригіналі (з 1)
    toc: list = field(default_factory=list)      # зміст для doc: [[рівень, назва, сторінка]]
    hidden_text: dict[int, HiddenText] = field(default_factory=dict)   # індекс у doc → шар
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
#  Спільні допоміжні функції
# --------------------------------------------------------------------------- #

def parse_pages(spec: str | None, n: int) -> list[int]:
    """'1-3,7' → [0, 1, 2, 6] (індекси з 0, лише ті, що існують)."""
    if not spec:
        return list(range(n))
    out: list[int] = []
    try:
        for part in spec.replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                first = int(a) if a else 1
                last = int(b) if b else n
                out.extend(range(first - 1, min(last, n)))
            else:
                out.append(int(part) - 1)
    except ValueError:
        raise InputError(f"Неправильний формат --pages: {spec!r} (приклад: 1-3,7,10-)") from None
    seen = set()
    pages = [p for p in out if 0 <= p < n and not (p in seen or seen.add(p))]
    if not pages:
        raise InputError(f"У документі {n} стор.; --pages {spec} не вибирає жодної")
    return pages


def remap_toc(toc: list, kept_pages: list[int], whole: bool) -> list:
    """Переносить зміст на вибрані сторінки (номери з 1) і виправляє рівні вкладеності."""
    pos = {p: k for k, p in enumerate(kept_pages, 1)}
    out = []
    for item in toc:
        lvl, title, page = item[0], item[1], item[2]
        if page in pos:
            out.append([lvl, title, pos[page]])
        elif whole and page < 1:
            out.append([lvl, title, -1])          # пункт без посилання
    prev = 0
    for item in out:
        item[0] = max(1, min(item[0], prev + 1))
        prev = item[0]
    return out


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name.lower())]


def _image_dpi(im: Image.Image, default: int) -> float:
    d = im.info.get("dpi")
    try:
        x = float(d[0] if isinstance(d, (tuple, list)) else d)
    except (TypeError, ValueError, IndexError):
        x = 0.0
    # 72/96 dpi та інші малі значення ставлять фотоапарати й редактори «за замовчуванням» —
    # справжньої роздільності вони не означають
    return x if 100 <= x <= 2400 else float(default)


def _normalize_mode(img: Image.Image) -> Image.Image:
    m = img.mode
    if m in ("1", "L", "RGB"):
        return img
    if m.startswith("I") or m == "F":                       # 16/32-бітні скани
        arr = np.asarray(img, dtype=np.float64)
        top = 65535.0 if arr.max() > 255 else 255.0
        return Image.fromarray(np.clip(arr * 255.0 / top, 0, 255).astype(np.uint8))
    if m in ("RGBA", "LA", "PA") or (m == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, "white")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")                               # P, CMYK, YCbCr, LAB...


def _frame_for_pdf(im: Image.Image, raw: bytes | None, default_dpi: int):
    """Кадр зображення → (байти для вставки в PDF, ширина, висота, dpi)."""
    dpi = _image_dpi(im, default_dpi)
    try:
        orientation = im.getexif().get(0x0112, 1)
    except Exception:
        orientation = 1
    # JPEG вставляємо як є (без перекодування), якщо його не треба повертати
    if raw is not None and im.format == "JPEG" and orientation in (0, 1) \
            and im.mode in ("L", "RGB", "CMYK"):
        return raw, im.size[0], im.size[1], dpi
    frame = ImageOps.exif_transpose(im) if orientation not in (0, 1) else im.copy()
    frame = _normalize_mode(frame)
    buf = io.BytesIO()
    if im.format == "JPEG":
        frame.save(buf, "JPEG", quality=95)
    else:
        frame.save(buf, "PNG")                              # без втрат; 1-біт лишається 1-бітом
    return buf.getvalue(), frame.size[0], frame.size[1], dpi


def images_to_pdf(sources: list[tuple[str, bytes]], default_dpi: int,
                  notes: list[str]) -> pymupdf.Document:
    doc = pymupdf.open()
    for name, data in sources:
        try:
            im = Image.open(io.BytesIO(data))
        except Exception:
            notes.append(f"пропущено (не зображення): {name}")
            continue
        with im:
            frames = getattr(im, "n_frames", 1)
            for k in range(frames):
                im.seek(k)
                stream, w, h, dpi = _frame_for_pdf(im, data if frames == 1 else None, default_dpi)
                page = doc.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
                page.insert_image(page.rect, stream=stream)
    if doc.page_count == 0:
        raise InputError("Не знайдено жодного зображення")
    return doc


# --------------------------------------------------------------------------- #
#  S-вирази DjVu (текстовий шар, закладки)
# --------------------------------------------------------------------------- #

class _Sym(str):
    """Символ (без лапок) у S-виразі — на відміну від рядка в лапках."""


_TOKEN_RE = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))', re.S)
_ESCAPES = {"n": b"\n", "t": b"\t", "r": b"\r", "b": b"\b", "f": b"\f", "v": b"\v",
            "a": b"\a", "\\": b"\\", '"': b'"'}


def _unescape(s: str) -> str:
    if "\\" not in s:
        return s
    out = bytearray()
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            nxt = s[i + 1]
            if nxt in "01234567":                 # \320\240 — байти UTF-8 у вісімковому вигляді
                j = i + 1
                while j < len(s) and j < i + 4 and s[j] in "01234567":
                    j += 1
                out.append(int(s[i + 1:j], 8) & 0xFF)
                i = j
                continue
            out += _ESCAPES.get(nxt, nxt.encode("utf-8"))
            i += 2
            continue
        out += c.encode("utf-8")
        i += 1
    return out.decode("utf-8", errors="replace")


def parse_sexprs(text: str) -> list:
    stack: list[list] = [[]]
    pos = 0
    while True:
        m = _TOKEN_RE.match(text, pos)
        if not m:
            break
        pos = m.end()
        lp, rp, string, atom = m.groups()
        if lp:
            node: list = []
            stack[-1].append(node)
            stack.append(node)
        elif rp:
            if len(stack) > 1:
                stack.pop()
        elif string is not None:
            stack[-1].append(_unescape(string))
        else:
            try:
                stack[-1].append(int(atom))
            except ValueError:
                stack[-1].append(_Sym(atom))
    return stack[0]


def _zone(node):
    """(тип x0 y0 x1 y1 ...) → (тип, bbox, дочірні зони, текст) або None."""
    if not isinstance(node, list) or len(node) < 5 or not isinstance(node[0], _Sym):
        return None
    if not all(isinstance(v, int) for v in node[1:5]):
        return None
    kids = [c for c in node[5:] if isinstance(c, list)]
    text = "".join(c for c in node[5:] if isinstance(c, str) and not isinstance(c, _Sym))
    return str(node[0]), tuple(node[1:5]), kids, text


def djvu_text_to_lines(root: list) -> HiddenText | None:
    """Дерево (page (column (region (para (line (word …)))))) → рядки зі словами."""
    z = _zone(root)
    if z is None or z[0] != "page":
        return None
    width, height = z[1][2], z[1][3]
    if width <= 0 or height <= 0:
        return None
    lines: list = []

    def flip(b):                                  # у DjVu початок координат — знизу зліва
        x0, y0, x1, y1 = b
        return (min(x0, x1), height - max(y0, y1), max(x0, x1), height - min(y0, y1))

    def leaf_text(node) -> str:
        zz = _zone(node)
        if zz is None:
            return ""
        return "".join(leaf_text(k) for k in zz[2]) if zz[2] else zz[3]

    def walk(node):
        zz = _zone(node)
        if zz is None:
            return
        kind, bbox, kids, text = zz
        if kind == "line":
            words = []
            for k in kids:
                zk = _zone(k)
                t = leaf_text(k).strip()
                if zk is not None and t:
                    words.append((t, flip(zk[1])))
            if not kids and text.strip():          # рядок без поділу на слова
                words.append((text.strip(), flip(bbox)))
            if words:
                lines.append((flip(bbox), words))
        elif kind in ("word", "char"):             # слово поза рядком
            t = leaf_text(node).strip()
            if t:
                lines.append((flip(bbox), [(t, flip(bbox))]))
        elif kids:
            for k in kids:
                walk(k)
        elif text.strip():                         # блок тексту без рядків: ділимо порівну
            rows = [r.strip() for r in text.splitlines() if r.strip()]
            x0, y0, x1, y1 = flip(bbox)
            step = (y1 - y0) / len(rows)
            for k, r in enumerate(rows):
                lb = (x0, int(y0 + k * step), x1, int(y0 + (k + 1) * step))
                lines.append((lb, [(r, lb)]))

    walk(root)
    return HiddenText(width, height, lines) if lines else None


# --------------------------------------------------------------------------- #
#  DjVu (DjVuLibre)
# --------------------------------------------------------------------------- #

_DJVU_HINT = ("Для DjVu потрібен DjVuLibre:\n"
              "  Ubuntu/Debian: sudo apt install djvulibre-bin\n"
              "  macOS:         brew install djvulibre\n"
              "  Windows:       інсталятор DjVuLibre з https://djvu.sourceforge.net/")


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for d in (r"C:\Program Files (x86)\DjVuLibre", r"C:\Program Files\DjVuLibre",
              "/opt/homebrew/bin", "/usr/local/bin"):
        for cand in (os.path.join(d, name + ".exe"), os.path.join(d, name)):
            if os.path.isfile(cand):
                return cand
    return None


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise InputError(f"{os.path.basename(cmd[0])}: {err[0] if err else 'помилка'}")
    return r.stdout.decode("utf-8", errors="replace")


def _djvu_hidden_text(djvused: str, path: str) -> dict[int, HiddenText]:
    """Усі приховані текстові шари одним викликом (output-txt)."""
    out = _run([djvused, "-u", path, "-e", "output-txt"])
    result: dict[int, HiddenText] = {}
    page = None
    buf: list[str] | None = None
    for line in out.splitlines():
        if buf is not None:
            if line.strip() == ".":
                exprs = parse_sexprs("\n".join(buf))
                ht = djvu_text_to_lines(exprs[0]) if exprs else None
                if ht and page:
                    result[page] = ht
                buf = None
            else:
                buf.append(line)
            continue
        m = re.match(r"\s*select\b.*#\s*page\s+(\d+)", line)
        if m:
            page = int(m.group(1))
        elif line.strip() == "set-txt" and page:
            buf = []
    return result


def _djvu_outline(djvused: str, path: str) -> list:
    names: dict[str, int] = {}
    for line in _run([djvused, "-u", path, "-e", "ls"]).splitlines():
        m = re.match(r"\s*(\d+)\s+P\s+\d+\s+(.+?)\s*(?:\sT=.*)?$", line)
        if m:
            names[m.group(2)] = int(m.group(1))
    exprs = parse_sexprs(_run([djvused, "-u", path, "-e", "print-outline"]))
    if not exprs or not isinstance(exprs[0], list) or not exprs[0] or exprs[0][0] != "bookmarks":
        return []
    toc: list = []

    def target(url) -> int:
        if not isinstance(url, str) or not url.startswith("#"):
            return -1
        ref = url[1:]
        if ref.isdigit():
            return int(ref)
        return names.get(ref, -1)

    def walk(items, level):
        for it in items:
            if not isinstance(it, list) or len(it) < 2 or not isinstance(it[0], str):
                continue
            toc.append([level, it[0].strip() or "—", target(it[1])])
            walk(it[2:], level + 1)

    walk(exprs[0][1:], 1)
    return toc


def _ascii_safe_djvu(path: str, tmpdir: str) -> str:
    """Windows: DjVuLibre може не відкрити шлях з кирилицею — копіюємо файл під ASCII-ім'ям.
    Лише для однофайлових DjVu (bundled): «indirect» книга складається з багатьох файлів."""
    if os.name != "nt" or path.isascii():
        return path
    with open(path, "rb") as f:
        head = f.read(25)           # AT&T FORM <розмір> DJVM DIRM <розмір> <прапорці>
    single = head[12:16] == b"DJVU"
    bundled = head[12:16] == b"DJVM" and head[16:20] == b"DIRM" and len(head) == 25 \
        and head[24] & 0x80
    if not (single or bundled):
        return path
    dst = os.path.join(tmpdir, "input.djvu")
    shutil.copyfile(path, dst)
    return dst


def load_djvu(path: str, pages: str | None, max_color_dpi: int, jpeg_quality: int,
              jobs: int, progress) -> LoadedInput:
    ddjvu, djvused = _find_tool("ddjvu"), _find_tool("djvused")
    if not ddjvu or not djvused:
        raise InputError(_DJVU_HINT)
    try:
        n = int(_run([djvused, path, "-e", "n"]).strip())
    except ValueError:
        raise InputError("Не вдалося прочитати DjVu (пошкоджений файл?)") from None
    ids = parse_pages(pages, n)
    numbers = [i + 1 for i in ids]
    notes: list[str] = []
    try:
        texts = _djvu_hidden_text(djvused, path)
    except InputError as e:
        texts = {}
        notes.append(f"прихований текст DjVu не прочитано ({e}) — буде OCR")
    try:
        toc = remap_toc(_djvu_outline(djvused, path), numbers, whole=pages is None)
    except InputError as e:
        toc = []
        notes.append(f"зміст DjVu не прочитано ({e})")
    tmp = tempfile.TemporaryDirectory(prefix="pdf_ocr_djvu_")
    path = _ascii_safe_djvu(path, tmp.name)

    def render(pno: int):
        tif = os.path.join(tmp.name, f"p{pno}.tif")
        try:
            # чорно-білі сторінки ddjvu пише як 1-біт G4, кольорові — як JPEG у TIFF
            r = subprocess.run([ddjvu, "-format=tiff", "-quality=95", f"-page={pno}", path, tif],
                               capture_output=True)
            if r.returncode != 0 or not os.path.isfile(tif) or os.path.getsize(tif) == 0:
                err = r.stderr.decode("utf-8", errors="replace").strip()
                return pno, None, err or "не вдалося декодувати сторінку"
            with Image.open(tif) as im:
                im.load()
                # у DjVu роздільність записана завжди й справжня (на відміну від фото)
                d = im.info.get("dpi") or (300,)
                dpi = float(d[0] if isinstance(d, (tuple, list)) else d) or 300.0
                w, h = im.size
                if im.mode == "1":
                    with open(tif, "rb") as f:
                        data = f.read()               # MuPDF зберігає це компактно (~5–60 КБ)
                else:
                    img = _normalize_mode(im)
                    if dpi > max_color_dpi:           # кольорові сторінки 600 dpi → --dpi
                        k = max_color_dpi / dpi
                        img = img.resize((max(1, round(w * k)), max(1, round(h * k))),
                                         Image.LANCZOS)
                    buf = io.BytesIO()
                    img.save(buf, "JPEG", quality=jpeg_quality, optimize=True)
                    data = buf.getvalue()
            return pno, (w, h, dpi, data), None
        except Exception as e:                        # одна погана сторінка не зупиняє книгу
            return pno, None, str(e)
        finally:
            if os.path.exists(tif):
                os.remove(tif)

    doc = pymupdf.open()
    hidden: dict[int, HiddenText] = {}
    last_size = (595.0, 842.0)
    try:
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            for k, (pno, res, err) in enumerate(ex.map(render, numbers)):
                if res is None:
                    notes.append(f"DjVu стор. {pno}: {err} — вставлено порожню сторінку")
                    doc.new_page(width=last_size[0], height=last_size[1])
                else:
                    w, h, dpi, data = res
                    last_size = (w * 72 / dpi, h * 72 / dpi)
                    page = doc.new_page(width=last_size[0], height=last_size[1])
                    page.insert_image(page.rect, stream=data)
                    ht = texts.get(pno)
                    # шар підходить, лише якщо збігаються розміри (повернуті сторінки — ні)
                    if ht and (ht.width, ht.height) == (w, h):
                        hidden[k] = ht
                progress(f"DjVu → PDF: {k + 1}/{len(numbers)}")
    finally:
        tmp.cleanup()
    if texts and not hidden:
        notes.append("прихований текст DjVu не збігся з розмірами сторінок — буде OCR")
    doc.set_toc(toc)
    return LoadedInput(doc, "DjVu", numbers, toc, hidden, notes)


# --------------------------------------------------------------------------- #
#  Формати, які відкриває PyMuPDF (EPUB, MOBI, FB2, XPS)
# --------------------------------------------------------------------------- #

def _epub_metadata(path: str) -> dict:
    """MuPDF повертає для EPUB назву «EPUB» — читаємо dc:title/dc:creator з OPF."""
    try:
        with zipfile.ZipFile(path) as z:
            cont = ET.fromstring(z.read("META-INF/container.xml"))
            opf_path = next(el.get("full-path") for el in cont.iter()
                            if el.tag.endswith("rootfile"))
            opf = ET.fromstring(z.read(opf_path))
    except Exception:
        return {}
    md: dict[str, str] = {}
    authors = []
    for el in opf.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        txt = (el.text or "").strip()
        if not txt:
            continue
        if tag == "title" and "title" not in md:
            md["title"] = txt
        elif tag == "creator":
            authors.append(txt)
        elif tag == "subject":
            md["subject"] = md.get("subject", "") + ("; " if "subject" in md else "") + txt
    if authors:
        md["author"] = ", ".join(authors)
    return md


def _convert_mupdf(src: pymupdf.Document, kind: str, pages: str | None,
                   metadata: dict) -> LoadedInput:
    if src.needs_pass:
        raise InputError("Документ захищено паролем")
    toc = src.get_toc(simple=True)
    doc = pymupdf.open("pdf", src.convert_to_pdf())
    ids = parse_pages(pages, doc.page_count)
    if pages:
        doc.select(ids)
    numbers = [i + 1 for i in ids]
    toc = remap_toc(toc, numbers, whole=pages is None)
    doc.set_toc(toc)
    md = {k: v for k, v in metadata.items() if v}
    if md:
        doc.set_metadata(md)
    return LoadedInput(doc, kind, numbers, toc)


# --------------------------------------------------------------------------- #
#  Головна функція
# --------------------------------------------------------------------------- #

def _sniff(path: str) -> str:
    """Визначає формат за вмістом, якщо розширення незнайоме."""
    with open(path, "rb") as f:
        head = f.read(80)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"AT&TFORM"):
        return "djvu"
    if head.startswith(b"PK"):
        return "zip"
    if head[60:68] in (b"BOOKMOBI", b"TEXtREAd"):
        return "mupdf"
    return "other"


def detect_kind(path: str) -> str:
    ext = os.path.splitext(path.lower())[1]
    if ext == ".pdf":
        return "pdf"
    if ext in DJVU_EXTS:
        return "djvu"
    if ext in MUPDF_TYPES:
        return "mupdf"
    if ext in ARCHIVE_EXTS:
        return "zip"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in (".cbr", ".cb7", ".rar", ".7z"):
        raise InputError("RAR/7z-архіви не підтримуються: розпакуйте або перепакуйте в ZIP/CBZ")
    return _sniff(path)


def load(path: str, *, pages: str | None = None, dpi: int = 300, jpeg_quality: int = 88,
         jobs: int = 1, progress=lambda msg: None) -> LoadedInput:
    """Відкриває файл будь-якого підтримуваного формату як PDF-документ."""
    if os.path.isdir(path):
        raise InputError(f"{path} — це тека; вкажіть файл")
    kind = detect_kind(path)
    ext = os.path.splitext(path.lower())[1]

    if kind == "pdf":
        try:
            doc = pymupdf.open(path)
        except Exception as e:
            raise InputError(f"Не вдалося відкрити PDF: {e}") from None
        if doc.needs_pass:
            raise InputError("PDF захищено паролем")
        ids = parse_pages(pages, doc.page_count)
        numbers = [i + 1 for i in ids]
        toc = remap_toc(doc.get_toc(simple=True), numbers, whole=pages is None)
        if pages:
            doc.select(ids)
            doc.set_toc(toc)
        return LoadedInput(doc, "PDF", numbers, toc)

    if kind == "djvu":
        return load_djvu(path, pages, dpi, jpeg_quality, jobs, progress)

    if kind == "mupdf":
        return _load_mupdf(path, MUPDF_TYPES.get(ext, "mobi"), pages)

    if kind == "zip":
        try:
            z = zipfile.ZipFile(path)
        except zipfile.BadZipFile:
            raise InputError("Пошкоджений ZIP-архів") from None
        with z:
            names = [nm for nm in z.namelist()
                     if not nm.endswith("/") and not nm.startswith("__MACOSX")
                     and not os.path.basename(nm).startswith(".")]
            if "mimetype" in names and z.read("mimetype").strip() == b"application/epub+zip":
                return _load_mupdf(path, "epub", pages)       # EPUB з іншим розширенням
            fb2 = [nm for nm in names if nm.lower().endswith(".fb2")]
            if fb2:                                            # книга.fb2.zip
                if len(fb2) > 1:
                    raise InputError("В архіві кілька FB2-файлів — розпакуйте потрібний")
                src = pymupdf.open(stream=z.read(fb2[0]), filetype="fb2")
                md = {k: (src.metadata or {}).get(k, "") for k in ("title", "author")}
                return _convert_mupdf(src, "FB2", pages, md)
            imgs = sorted((nm for nm in names if os.path.splitext(nm.lower())[1] in IMAGE_EXTS),
                          key=_natural_key)
            if not imgs:
                raise InputError("В архіві немає ні FB2/EPUB, ні зображень сторінок")
            notes: list[str] = []
            sources = [(nm, z.read(nm)) for nm in imgs]
        doc = images_to_pdf(sources, dpi, notes)
        return _finish_images(doc, "CBZ" if ext == ".cbz" else "ZIP (зображення)", pages, notes)

    # зображення (або невідоме розширення: спершу як зображення, потім через MuPDF)
    with open(path, "rb") as f:
        data = f.read()
    notes: list[str] = []
    try:
        doc = images_to_pdf([(os.path.basename(path), data)], dpi, notes)
    except InputError:
        if kind == "image":
            raise InputError("Не вдалося прочитати зображення (пошкоджений файл?)") from None
        try:
            return _load_mupdf(path, None, pages)
        except InputError:
            raise InputError(f"Невідомий формат файлу. Підтримуються: {SUPPORTED_TEXT}") from None
    return _finish_images(doc, "зображення", pages, notes)


def _load_mupdf(path: str, ftype: str | None, pages: str | None) -> LoadedInput:
    try:
        src = pymupdf.open(path, filetype=ftype) if ftype else pymupdf.open(path)
    except Exception as e:
        raise InputError(f"Не вдалося відкрити файл: {e}") from None
    if src.is_pdf:
        raise InputError("Файл є PDF з іншим розширенням — перейменуйте його на .pdf")
    md = dict(src.metadata or {})
    fmt = md.get("format", "")
    if ftype == "epub" or fmt.startswith("EPUB"):
        md.update(_epub_metadata(path))        # MuPDF повертає для EPUB назву «EPUB»
    if md.get("title", "") in ("EPUB", "MOBI", "FictionBook2", "XPS", fmt):
        md["title"] = ""
    md = {k: md.get(k, "") for k in ("title", "author", "subject", "keywords")}
    kind = {"epub": "EPUB", "mobi": "MOBI", "fb2": "FB2", "xps": "XPS"}.get(ftype or "", fmt or "e-book")
    return _convert_mupdf(src, kind, pages, md)


def _finish_images(doc: pymupdf.Document, kind: str, pages: str | None,
                   notes: list[str]) -> LoadedInput:
    ids = parse_pages(pages, doc.page_count)
    if pages:
        doc.select(ids)
    return LoadedInput(doc, kind, [i + 1 for i in ids], [], {}, notes)


if __name__ == "__main__":                 # швидка перевірка: python input_formats.py файл
    li = load(sys.argv[1], progress=lambda m: print(m, end="\r"))
    print(f"\n{li.kind}: {li.doc.page_count} стор., закладок {len(li.toc)}, "
          f"прихований текст на {len(li.hidden_text)} стор.")
    for n in li.notes:
        print("  ", n)
