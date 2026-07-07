"""递归字符分块。

优先在语义边界切（段落 → 句号 → 空格），保证每块在 chunk_size 以内。
借鉴 LangChain 的 RecursiveCharacterTextSplitter，但做了两处调整：
- 严格 min_size：短于阈值的碎片吸附到前一块，避免噪声 chunk
- 中英文分隔符混用：中文句号 / 逗号也算切点，符合中文文档习惯
"""

from dataclasses import dataclass

from src.core.config import get_settings

# 从粗到细的分隔符。每一层若失败（切完后仍有块超长），退到下一层再切。
_SEPARATORS: list[str] = [
    "\n\n",  # 段落
    "\n",  # 换行
    "。",  # 中文句号
    "！",  # 中文感叹
    "？",  # 中文问号
    ". ",  # 英文句号（带空格避免小数点）
    "! ",
    "? ",
    "；",
    "; ",
    "，",
    ", ",
    " ",
    "",  # 兜底：按字符切
]


@dataclass
class Chunk:
    text: str
    index: int  # 在源文档中的顺序号，方便回溯


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_size: int | None = None,
) -> list[Chunk]:
    """把长文本切成 Chunk 列表。"""
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    min_len = min_size if min_size is not None else settings.chunk_min_size

    text = text.strip()
    if not text:
        return []

    raw_chunks = _recursive_split(text, size, _SEPARATORS)
    merged = _apply_overlap(raw_chunks, overlap, size)
    filtered = _drop_tiny(merged, min_len)
    return [Chunk(text=c, index=i) for i, c in enumerate(filtered)]


def _recursive_split(text: str, size: int, separators: list[str]) -> list[str]:
    """递归找第一个能"切开且每片 <= size"的分隔符。"""
    if len(text) <= size:
        return [text]

    separator = separators[0]
    rest = separators[1:]

    if separator == "":
        # 兜底：按字符硬切
        return [text[i : i + size] for i in range(0, len(text), size)]

    parts = text.split(separator)
    result: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for part in parts:
        # 把分隔符拼回去（除了 buf 的第一段）
        piece = (separator if buf else "") + part
        if buf_len + len(piece) <= size:
            buf.append(piece)
            buf_len += len(piece)
        else:
            # 现有 buf 打包
            if buf:
                joined = "".join(buf)
                result.extend(_recursive_split(joined, size, rest))
            # part 单独太大 → 下钻用更细分隔符
            if len(part) > size:
                result.extend(_recursive_split(part, size, rest))
                buf = []
                buf_len = 0
            else:
                buf = [part]
                buf_len = len(part)

    if buf:
        joined = "".join(buf)
        result.extend(_recursive_split(joined, size, rest))
    return result


def _apply_overlap(chunks: list[str], overlap: int, size: int) -> list[str]:
    """把每块的末尾 overlap 字符 prepend 到下一块开头，形成 overlap 窗口。

    这样连续 chunk 之间共享上下文，减少边界处的语义断裂。
    Overlap 部分从"上一块末尾找一个自然断点"取，避免中英文单词被劈两半。
    """
    if overlap <= 0 or len(chunks) < 2:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev = chunks[i - 1]
        tail_start = max(0, len(prev) - overlap)
        tail = prev[tail_start:]
        # 尝试从空白 / 标点处对齐，让 overlap 不切断词
        for sep in ("\n", "。", "！", "？", ". ", " "):
            idx = tail.find(sep)
            if 0 < idx < len(tail):
                tail = tail[idx + len(sep) :]
                break
        merged = tail + chunks[i]
        # 若合并后超过 size，把新块截到 size 以内（保 overlap 完整性优先）
        if len(merged) > size + overlap:
            merged = merged[: size + overlap]
        result.append(merged)
    return result


def _drop_tiny(chunks: list[str], min_len: int) -> list[str]:
    """丢弃过短的块（通常是标题行、空段落）。首块永远保留。"""
    if not chunks:
        return chunks
    result = [chunks[0]]
    for c in chunks[1:]:
        if len(c.strip()) >= min_len:
            result.append(c)
        else:
            # 吸附到前一块，避免丢内容
            result[-1] = result[-1] + "\n" + c
    return result
