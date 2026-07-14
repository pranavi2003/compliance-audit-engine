"""Sentence-aware sliding-window chunker with stable chunk IDs for citations."""
import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    metadata: dict = field(default_factory=dict)


def chunk_document(doc_id: str, text: str, chunk_size: int = 480, overlap: int = 80) -> list[Chunk]:
    sentences = re.split(r"(?<=[.;\n])\s+", text.strip())
    chunks: list[Chunk] = []
    buf, buf_start, cursor = "", 0, 0
    for sent in sentences:
        if buf and len(buf) + len(sent) + 1 > chunk_size:
            chunks.append(Chunk(f"{doc_id}#c{len(chunks)}", doc_id, buf.strip(), buf_start))
            tail = buf[-overlap:] if overlap else ""
            buf, buf_start = tail, cursor - len(tail)
        buf += (" " if buf else "") + sent
        cursor += len(sent) + 1
        if buf_start == 0 and len(chunks) == 0:
            buf_start = 0
    if buf.strip():
        chunks.append(Chunk(f"{doc_id}#c{len(chunks)}", doc_id, buf.strip(), buf_start))
    return chunks
