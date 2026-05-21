#!/usr/bin/env python3
"""
Canvas/Emeritus LMS – Course Artifact Downloader & PDF Summary Generator
=========================================================================

INSTALL (once):
    pip install -r requirements.txt
    playwright install chromium

RUN:
    python canvas_downloader.py

    First run: a browser window opens. Log in, navigate to the modules page,
    then press ENTER in this terminal to start the scrape.
    Subsequent runs reuse the saved session (no login needed).

OUTPUT:
    ./Course_Artifacts/
    └── Module_01_<Name>/
        ├── <file>.pdf / .pptx / .docx  …  downloaded course files
        ├── <PageTitle>.md               …  Canvas page text (Markdown)
        ├── <PageTitle>.html             …  Canvas page raw HTML
        ├── video_links.txt              …  collected iframe/video URLs
        └── Chapter_Summary.pdf          …  compiled text summary
    manifest.json                        …  download manifest
    canvas_downloader.log                …  full run log
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from fpdf import FPDF
from playwright.async_api import (
    BrowserContext,
    Page,
    TimeoutError as PWTimeout,
    async_playwright,
)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG  — edit these to match your course
# ══════════════════════════════════════════════════════════════════════════════

COURSE_URL  = "https://classroom.emeritus.org/courses/15031/modules"
BASE_URL    = "https://classroom.emeritus.org"

OUTPUT_DIR  = Path("./Course_Artifacts")   # all downloads go here
PROFILE_DIR = Path("./browser_profile")   # persists cookies / login state

REQUEST_DELAY = 1.5    # polite delay (seconds) between HTTP requests
MAX_RETRIES   = 3
TIMEOUT_MS    = 45_000  # Playwright navigation timeout in milliseconds

# ══════════════════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("canvas_downloader.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
#  DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModuleItem:
    title: str
    item_type: str      # File | Page | ExternalUrl | Assignment | Quiz | Discussion | Unknown
    url: str
    local_path: Optional[Path] = None
    text_content: str  = ""
    downloaded: bool   = False


@dataclass
class CourseModule:
    name: str
    index: int
    local_dir: Path
    items: List[ModuleItem] = field(default_factory=list)


# ══════════════════════════════════════════════════════════════════════════════
#  PDF GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class ChapterPDF(FPDF):
    """Generates a clean chapter-summary PDF from scraped text content."""

    _TITLE_SIZE  = 22
    _HEAD_SIZE   = 14
    _BODY_SIZE   = 11
    _MARGIN      = 15
    _LINE_H      =  6

    def __init__(self, module_name: str):
        super().__init__()
        self.module_name = _to_latin1(module_name)
        self.set_auto_page_break(auto=True, margin=self._MARGIN + 5)
        self.set_margins(self._MARGIN, self._MARGIN, self._MARGIN)

    # ── mandatory FPDF overrides ──────────────────────────────────────────────

    def header(self):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 7, self.module_name, align="L")
        self.set_draw_color(200, 200, 200)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y() + 7,
                  self.w - self.r_margin, self.get_y() + 7)
        self.ln(10)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    # ── public builders ───────────────────────────────────────────────────────

    def add_cover(self, count: int):
        self.add_page()
        self.ln(35)
        self.set_font("Helvetica", "B", self._TITLE_SIZE)
        self.set_text_color(20, 50, 120)
        self.multi_cell(0, 11, self.module_name, align="C")
        self.ln(8)
        self.set_font("Helvetica", "", 13)
        self.set_text_color(80, 80, 80)
        self.multi_cell(0, 8, f"Chapter Summary  |  {count} resource(s)", align="C")
        self.ln(5)
        self.set_font("Helvetica", "I", 10)
        self.set_text_color(120, 120, 120)
        self.multi_cell(0, 7, "Auto-generated by Canvas Downloader", align="C")

    def add_section(self, title: str, text: str):
        self.add_page()
        # section heading with tinted background
        self.set_fill_color(235, 242, 255)
        self.set_font("Helvetica", "B", self._HEAD_SIZE)
        self.set_text_color(20, 50, 120)
        self.multi_cell(0, 9, _to_latin1(title), fill=True)
        self.ln(3)
        # body text
        self.set_font("Helvetica", "", self._BODY_SIZE)
        self.set_text_color(35, 35, 35)
        body = _to_latin1(text).strip() or "[No text content available for this item]"
        self.multi_cell(0, self._LINE_H, body)


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _to_latin1(text: str) -> str:
    """Normalise whitespace and replace characters outside the latin-1 range.

    fpdf2's built-in Helvetica font is latin-1 only; anything outside that
    range must be substituted before calling multi_cell / cell.
    """
    if not text:
        return ""
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    out = []
    for ch in text:
        try:
            ch.encode("latin-1")
            out.append(ch)
        except UnicodeEncodeError:
            out.append("?")
    return "".join(out)


def _safe_dir(name: str, max_len: int = 60) -> str:
    """Return a filesystem-safe directory name component."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", "_", name).strip("_. ")
    return name[:max_len] or "Unnamed"


def _safe_filename(name: str) -> str:
    """Sanitise a filename while preserving its extension."""
    p = Path(name)
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", p.stem)
    stem = re.sub(r"\s+", "_", stem).rstrip(".")
    return (stem[:100] + p.suffix) if p.suffix else stem[:100]


def _pw_cookies_to_dict(cookies: list) -> dict:
    return {c["name"]: c["value"] for c in cookies}


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE-LEVEL HELPERS  (used by multiple classes)
# ══════════════════════════════════════════════════════════════════════════════

def _find_main_content(soup: BeautifulSoup):
    """Return the most likely 'main content' element from a Canvas page."""
    for sel in (
        "#wiki_page_show .user_content",
        ".user_content",
        "#assignment_show .description",
        "#quiz_show .quiz-header",
        "article.canvas-wide-content",
        "div#content",
        "main",
        "body",
    ):
        el = soup.select_one(sel)
        if el:
            return el
    return None


def _save_video_links(soup: BeautifulSoup, module: CourseModule, page_title: str):
    """Append any discovered video URLs to video_links.txt in the module dir."""
    found: List[str] = []

    for iframe in soup.select("iframe[src]"):
        src = iframe["src"]
        if any(k in src for k in ("youtube", "vimeo", "kaltura", "media.emeritus", "video")):
            found.append(src)

    for a in soup.select("a[href]"):
        href = a.get("href", "")
        if any(k in href for k in ("youtube.com/watch", "youtu.be", "vimeo.com")):
            found.append(href)

    if not found:
        return

    vf = module.local_dir / "video_links.txt"
    with vf.open("a", encoding="utf-8") as fh:
        fh.write(f"\n# {page_title}\n")
        for link in found:
            fh.write(f"  {link}\n")
    log.info("    + %d video link(s) → %s", len(found), vf.name)


def _extract_pdf_text(path: Path) -> str:
    """Best-effort text extraction from a local PDF (tries two libraries)."""

    # primary: pypdf (fast, pure-python)
    try:
        from pypdf import PdfReader  # type: ignore
        reader = PdfReader(str(path))
        pages  = [pg.extract_text() or "" for pg in reader.pages]
        result = "\n\n".join(p for p in pages if p.strip())
        if result.strip():
            return result
    except Exception:
        pass

    # fallback: pdfminer.six (slower but more accurate layout)
    try:
        from pdfminer.high_level import extract_text as pm_extract  # type: ignore
        return pm_extract(str(path)) or ""
    except Exception:
        pass

    return ""


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN SCRAPER
# ══════════════════════════════════════════════════════════════════════════════

class CanvasScraper:

    def __init__(self):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        self._cookies: dict = {}

    # ── top-level entry point ─────────────────────────────────────────────────

    async def run(self):
        async with async_playwright() as pw:
            ctx = await pw.chromium.launch_persistent_context(
                str(PROFILE_DIR),
                headless=False,
                viewport={"width": 1280, "height": 900},
                args=["--disable-blink-features=AutomationControlled"],
                accept_downloads=True,
            )
            page = await ctx.new_page()
            await self._ensure_logged_in(page, ctx)
            modules = await self._scrape_all_modules(page, ctx)
            await ctx.close()

        log.info("─" * 60)
        log.info("Download phase complete. Generating chapter PDFs …")
        self._generate_all_pdfs(modules)
        self._write_manifest(modules)
        log.info("─" * 60)
        log.info("All done!  Artifacts → %s", OUTPUT_DIR.resolve())

    # ── authentication ────────────────────────────────────────────────────────

    async def _ensure_logged_in(self, page: Page, ctx: BrowserContext):
        log.info("Opening course URL …")
        try:
            await page.goto(COURSE_URL, wait_until="domcontentloaded",
                            timeout=TIMEOUT_MS)
        except PWTimeout:
            log.warning("Initial page load timed out – continuing.")
        await page.wait_for_timeout(2000)

        current = page.url
        if "login" in current or "sign_in" in current:
            print("\n" + "═" * 60)
            print("  MANUAL LOGIN REQUIRED")
            print("  1. Log in inside the browser window that just opened.")
            print("  2. Navigate until you can see the course modules page.")
            print("  3. Press ENTER here to continue the scrape.")
            print("═" * 60)
            input("\n  Press ENTER when ready › ")
        else:
            log.info("Existing session detected – skipping manual login.")

        raw = await ctx.cookies()
        self._cookies = _pw_cookies_to_dict(raw)
        log.info("Session captured (%d cookies).", len(self._cookies))

    # ── modules page ─────────────────────────────────────────────────────────

    async def _scrape_all_modules(self, page: Page,
                                  ctx: BrowserContext) -> List[CourseModule]:
        log.info("Loading modules page …")
        try:
            await page.goto(COURSE_URL, wait_until="networkidle",
                            timeout=TIMEOUT_MS)
        except PWTimeout:
            log.warning("networkidle timed out, proceeding with current DOM.")

        # try to expand all collapsed modules (Canvas has an expand-all button)
        for sel in (
            "#expand_collapse_all",
            "button.expand_collapse_all",
            "[title='Expand All']",
            "[aria-label='Expand All']",
        ):
            try:
                btn = await page.query_selector(sel)
                if btn:
                    await btn.click()
                    await page.wait_for_timeout(1500)
                    log.info("Clicked 'Expand All' button.")
                    break
            except Exception:
                pass

        await page.wait_for_timeout(2000)
        html = await page.content()
        soup = BeautifulSoup(html, "lxml")

        mod_els = soup.select(".context_module")
        if not mod_els:
            log.error(
                "No .context_module elements found! "
                "Are you logged in and on the right page?"
            )
            return []

        log.info("Detected %d module(s).", len(mod_els))
        modules: List[CourseModule] = []

        for idx, el in enumerate(mod_els, start=1):
            module = await self._parse_module(el, idx, page)
            modules.append(module)
            log.info(
                "[%d/%d] %-50s → %d item(s)",
                idx, len(mod_els), module.name[:50], len(module.items),
            )

        return modules

    # ── single module ─────────────────────────────────────────────────────────

    async def _parse_module(self, el, idx: int, page: Page) -> CourseModule:
        # locate module name from various Canvas HTML patterns
        name_el = (
            el.select_one(".ig-header .name")
            or el.select_one(".ig-header-title")
            or el.select_one("h2.title")
            or el.select_one("span.name")
        )
        raw_name  = name_el.get_text(strip=True) if name_el else f"Module {idx}"
        dir_label = f"Module_{idx:02d}_{_safe_dir(raw_name)}"
        local_dir = OUTPUT_DIR / dir_label
        local_dir.mkdir(parents=True, exist_ok=True)

        module = CourseModule(name=raw_name, index=idx, local_dir=local_dir)

        for item_el in el.select("li.context_module_item"):
            item = await self._parse_item(item_el, module, page)
            if item:
                module.items.append(item)
            await asyncio.sleep(0.2)

        return module

    # ── single item ───────────────────────────────────────────────────────────

    async def _parse_item(self, el, module: CourseModule,
                          page: Page) -> Optional[ModuleItem]:
        classes_str = " ".join(el.get("class", []))
        item_type   = self._detect_item_type(classes_str, el)
        if item_type is None:
            return None  # sub-header / spacer – skip silently

        link = (
            el.select_one("a.ig-title")
            or el.select_one("a.title")
            or el.select_one(".item_name a")
            or el.select_one("a[href]")
        )
        if not link:
            return None

        title = link.get_text(strip=True) or "Untitled"
        href  = link.get("href", "")
        if not href or href.startswith("#"):
            return None

        url  = urljoin(BASE_URL, href)
        item = ModuleItem(title=title, item_type=item_type, url=url)
        log.info("    [%-14s] %s", item_type, title[:70])

        try:
            await self._download_item(item, module, page)
        except Exception as exc:
            log.error("    ERROR on '%s': %s", title[:60], exc)

        return item

    # ── type detection ────────────────────────────────────────────────────────

    @staticmethod
    def _detect_item_type(classes_str: str, el) -> Optional[str]:
        # Canvas class-name → canonical item type
        mapping = {
            "sub_header":       None,        # section divider, always skip
            "attachment":       "File",
            "wiki_page":        "Page",
            "external_url":     "ExternalUrl",
            "assignment":       "Assignment",
            "quiz":             "Quiz",
            "discussion_topic": "Discussion",
        }
        for key, val in mapping.items():
            if key in classes_str:
                return val

        # Canvas 3+ stores type in data attributes
        data_type = el.get("data-type") or el.get("data-item-type", "")
        if data_type:
            return data_type.title()

        return "Unknown"

    # ── download dispatcher ───────────────────────────────────────────────────

    async def _download_item(self, item: ModuleItem, module: CourseModule,
                              page: Page):
        await asyncio.sleep(REQUEST_DELAY)

        if item.item_type == "File":
            self._download_file(item, module)
        elif item.item_type == "ExternalUrl":
            self._save_external_url(item, module)
        else:
            # Page, Assignment, Quiz, Discussion, Unknown → scrape with browser
            await self._scrape_page(item, module, page)

    # ── binary file download ──────────────────────────────────────────────────

    def _download_file(self, item: ModuleItem, module: CourseModule):
        """Download a Canvas file, following its redirect chain."""
        headers = {"User-Agent": "Mozilla/5.0 (compatible; CourseDownloader/1.0)"}

        # Canvas file-view URLs need ?download_frd=1 to force a download
        dl_url = item.url
        if "/files/" in dl_url and "/download" not in dl_url:
            dl_url = dl_url.rstrip("/") + "/download?download_frd=1"

        for attempt in range(MAX_RETRIES):
            try:
                r = requests.get(
                    dl_url,
                    cookies=self._cookies,
                    headers=headers,
                    stream=True,
                    allow_redirects=True,
                    timeout=60,
                )

                if r.status_code == 401:
                    log.warning("    401 Unauthorized – session may have expired.")
                    return
                if r.status_code != 200:
                    log.warning("    HTTP %d → skipping.", r.status_code)
                    return

                fname = self._fname_from_response(r, item.title)
                dest  = module.local_dir / fname

                if dest.exists():
                    log.info("    Skip (exists): %s", fname)
                    item.local_path  = dest
                    item.downloaded  = True
                    if dest.suffix.lower() == ".pdf":
                        item.text_content = _extract_pdf_text(dest)
                    return

                with dest.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=65_536):
                        fh.write(chunk)

                size_kb = dest.stat().st_size / 1024
                log.info("    Saved: %s  (%.1f KB)", fname, size_kb)
                item.local_path = dest
                item.downloaded = True

                if dest.suffix.lower() == ".pdf":
                    item.text_content = _extract_pdf_text(dest)
                return

            except requests.RequestException as exc:
                if attempt == MAX_RETRIES - 1:
                    log.error("    Download failed after %d tries: %s",
                              MAX_RETRIES, exc)
                    return
                wait = 2 ** (attempt + 1)
                log.warning("    Retry %d/%d in %ds …", attempt + 1, MAX_RETRIES, wait)
                time.sleep(wait)

    @staticmethod
    def _fname_from_response(r: requests.Response, fallback: str) -> str:
        """Parse filename from Content-Disposition or the final URL."""
        cd = r.headers.get("Content-Disposition", "")
        fname = ""
        if cd:
            # RFC 5987: filename*=UTF-8''...
            m = re.search(r"filename\*=(?:UTF-8'')?([^\s;]+)", cd, re.IGNORECASE)
            if m:
                fname = unquote(m.group(1).strip("\"'"))
            else:
                m = re.search(r'filename=["\']?([^"\'\n;]+)', cd, re.IGNORECASE)
                if m:
                    fname = unquote(m.group(1).strip("\"' "))
        if not fname:
            fname = unquote(Path(urlparse(r.url).path).name)
        if not fname:
            fname = _safe_dir(fallback) + ".bin"
        return _safe_filename(fname)

    # ── Canvas page / assignment scraper ──────────────────────────────────────

    async def _scrape_page(self, item: ModuleItem, module: CourseModule,
                           page: Page):
        try:
            await page.goto(item.url, wait_until="domcontentloaded",
                            timeout=TIMEOUT_MS)
            await page.wait_for_timeout(1500)
        except PWTimeout:
            log.warning("    Timeout loading page: %s", item.url)
            return
        except Exception as exc:
            log.error("    Navigation error: %s", exc)
            return

        html    = await page.content()
        soup    = BeautifulSoup(html, "lxml")
        content = _find_main_content(soup)

        text = content.get_text(separator="\n", strip=True) if content else ""
        item.text_content = text

        safe      = _safe_dir(item.title)
        md_path   = module.local_dir / f"{safe}.md"
        html_path = module.local_dir / f"{safe}.html"

        md_body = f"# {item.title}\n\nSource: {item.url}\n\n---\n\n{text}"
        try:
            md_path.write_text(md_body, encoding="utf-8")
            if content:
                html_path.write_text(str(content), encoding="utf-8")
        except OSError as exc:
            log.error("    Cannot write file: %s", exc)
            return

        item.local_path = md_path
        item.downloaded = True
        log.info("    Saved page (%d chars) → %s", len(text), md_path.name)

        _save_video_links(soup, module, item.title)

    # ── external URL ──────────────────────────────────────────────────────────

    @staticmethod
    def _save_external_url(item: ModuleItem, module: CourseModule):
        fname = module.local_dir / f"{_safe_dir(item.title)}_link.txt"
        fname.write_text(
            f"Title  : {item.title}\nURL    : {item.url}\n",
            encoding="utf-8",
        )
        item.local_path  = fname
        item.downloaded  = True
        item.text_content = f"External Resource: {item.title}\nURL: {item.url}"
        log.info("    Saved link → %s", fname.name)

    # ── chapter PDF generation ────────────────────────────────────────────────

    def _generate_all_pdfs(self, modules: List[CourseModule]):
        generated = 0
        for m in modules:
            text_items = [it for it in m.items if it.text_content.strip()]
            if not text_items:
                log.info("[PDF] %s – no text content, skipping.", m.name[:60])
                continue
            pdf = ChapterPDF(m.name)
            pdf.add_cover(len(text_items))
            for it in text_items:
                pdf.add_section(it.title, it.text_content)
            out = m.local_dir / "Chapter_Summary.pdf"
            pdf.output(str(out))
            log.info("[PDF] Generated → %s", out)
            generated += 1
        log.info("[PDF] %d chapter summary PDF(s) generated.", generated)

    # ── manifest ──────────────────────────────────────────────────────────────

    @staticmethod
    def _write_manifest(modules: List[CourseModule]):
        data = []
        for m in modules:
            data.append({
                "module"    : m.name,
                "directory" : str(m.local_dir.relative_to(Path.cwd())),
                "items"     : [
                    {
                        "title"      : it.title,
                        "type"       : it.item_type,
                        "url"        : it.url,
                        "downloaded" : it.downloaded,
                        "local_path" : str(it.local_path or ""),
                    }
                    for it in m.items
                ],
            })
        manifest_path = OUTPUT_DIR / "manifest.json"
        manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        log.info("Manifest → %s", manifest_path)


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

async def main():
    log.info("═" * 60)
    log.info("  Canvas / Emeritus LMS  –  Course Artifact Downloader")
    log.info("═" * 60)
    log.info("Course  : %s", COURSE_URL)
    log.info("Output  : %s", OUTPUT_DIR.resolve())
    log.info("Profile : %s", PROFILE_DIR.resolve())
    log.info("─" * 60)
    try:
        await CanvasScraper().run()
    except KeyboardInterrupt:
        log.info("Interrupted by user (Ctrl-C).")
    except Exception as exc:
        log.exception("Fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
