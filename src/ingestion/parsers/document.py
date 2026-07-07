"""统一的文档解析入口。按扩展名分派到具体 parser，返回纯文本 + 元数据。

阶段 1 支持 md / txt / pdf。阶段 2+ 引入 Docling/MinerU 处理复杂 PDF、表格、公式。
"""

from pathlib import Path
from typing import TypedDict

import fitz  # pymupdf


class ParsedDocument(TypedDict):
    text: str
    metadata: dict


_SUPPORTED_TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".text"}
_SUPPORTED_PDF_SUFFIXES = {".pdf"}


def parse(file_path: Path) -> ParsedDocument:
    """按扩展名解析文件为纯文本 + 元数据。"""
    suffix = file_path.suffix.lower()
    if suffix in _SUPPORTED_TEXT_SUFFIXES:
        return _parse_text(file_path)
    if suffix in _SUPPORTED_PDF_SUFFIXES:
        return _parse_pdf(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def is_supported(file_path: Path | str) -> bool:
    suffix = Path(file_path).suffix.lower()
    return suffix in _SUPPORTED_TEXT_SUFFIXES or suffix in _SUPPORTED_PDF_SUFFIXES


def _parse_text(file_path: Path) -> ParsedDocument:
    # 尝试 utf-8，失败退回 gbk（Windows 常见中文编码）。生产会先跑
    # chardet 探测，但阶段 1 简化为两步 fallback。
    for encoding in ("utf-8", "gbk"):
        try:
            text = file_path.read_text(encoding=encoding)
            return {
                "text": text,
                "metadata": {"format": file_path.suffix.lower().lstrip("."), "encoding": encoding},
            }
        except UnicodeDecodeError:
            continue
    # 最后兜底：忽略非法字符
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return {
        "text": text,
        "metadata": {"format": file_path.suffix.lower().lstrip("."), "encoding": "utf-8-replace"},
    }


def _parse_pdf(file_path: Path) -> ParsedDocument:
    """pymupdf 提取纯文本。快、轻、支持中英文。

    阶段 1 只取正文文本，不管表格 / 图片 / 公式；如果需要保留结构，
    阶段 2 会切到 Docling 或 MinerU。
    """
    doc = fitz.open(str(file_path))
    try:
        pages: list[str] = []
        for page in doc:
            # "text" 模式返回按阅读顺序拼接的纯文本，通常够用
            pages.append(page.get_text("text"))  # type: ignore[attr-defined]
        text = "\n\n".join(pages).strip()
        return {
            "text": text,
            "metadata": {
                "format": "pdf",
                "page_count": doc.page_count,
            },
        }
    finally:
        doc.close()
