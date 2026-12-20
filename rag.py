import json
import re
from pathlib import Path


KNOWLEDGE_PATH = Path(__file__).with_name("knowledge.md")


def load_chunks(path: Path = KNOWLEDGE_PATH) -> list[dict[str, str]]:
    chunks = []
    content = path.read_text(encoding="utf-8-sig")
    for document in re.split(r"^# ", content, flags=re.MULTILINE)[1:]:
        heading, *sections = re.split(r"^## ", document, flags=re.MULTILINE)
        document_id, title = heading.strip().split(" | ", maxsplit=1)
        for number, section in enumerate(sections, 1):
            section_title, text = section.split("\n", maxsplit=1)
            chunks.append({
                "chunk_id": f"{document_id}:{number}",
                "document_id": document_id,
                "title": title,
                "section": section_title.strip(),
                "source": path.name,
                "text": text.strip(),
            })
    return chunks


if __name__ == "__main__":
    print(json.dumps(load_chunks(), ensure_ascii=False, indent=2))
