"""Page-level document structure extraction and evidence relationship linking."""
import re


_CAPTION = re.compile(r"^\s*(fig(?:ure)?\.?|table)\s*\d+[.:]?\s+", re.IGNORECASE)
_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*\.?\s+)?[A-Z][A-Za-z0-9 ,:()/-]{2,90}$")


def classify_block(text: str) -> str:
    value = " ".join(text.split())
    if not value:
        return "empty"
    if _CAPTION.match(value):
        return "caption"
    if _HEADING.match(value) and len(value.split()) <= 14:
        return "heading"
    if len(value.split()) < 12:
        return "short_text"
    return "paragraph"


def build_page_structure(blocks: list[dict], page_number: int) -> list[dict]:
    """Annotate ordered PDF blocks and connect captions to nearby prose."""
    output = []
    previous_heading = None
    captions = []
    ordered = sorted(blocks, key=lambda item: (item["bbox"][1], item["bbox"][0]))
    for order, block in enumerate(ordered):
        text = " ".join(block.get("text", "").split())
        kind = classify_block(text)
        if kind == "heading":
            previous_heading = text
        item = {
            "page_number": page_number,
            "reading_order": order,
            "element_type": kind,
            "bbox": [round(float(value), 2) for value in block["bbox"]],
            "section_heading": previous_heading,
            "text": text,
            "related_element_ids": [],
            "element_id": f"p{page_number}-e{order}",
        }
        if kind == "caption":
            captions.append(item)
        output.append(item)

    prose = [
        item for item in output
        if item["element_type"] in {"paragraph", "short_text"}
    ]
    for caption in captions:
        if prose:
            caption_center = (caption["bbox"][1] + caption["bbox"][3]) / 2
            nearest = min(
                prose,
                key=lambda item: abs(
                    (item["bbox"][1] + item["bbox"][3]) / 2 - caption_center
                ),
            )
            caption["related_element_ids"] = [nearest["element_id"]]
    return output
