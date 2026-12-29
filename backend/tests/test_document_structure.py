from rag_compass.document_structure import build_page_structure, classify_block


def test_classifies_heading_caption_and_paragraph():
    assert classify_block("2.1 Experimental Setup") == "heading"
    assert classify_block("Figure 2: Accuracy by model size") == "caption"
    assert classify_block("The proposed method improves recall on the test corpus.") == "paragraph"


def test_page_structure_preserves_reading_order_and_heading_context():
    nodes = build_page_structure([
        {"text": "3. EXPERIMENTS", "bbox": (10, 10, 200, 30)},
        {
            "text": "We evaluate the model on three datasets with consistent settings.",
            "bbox": (10, 40, 500, 90),
        },
        {"text": "Figure 3: Retrieval performance across methods", "bbox": (10, 110, 400, 130)},
    ], 2)
    assert [node["reading_order"] for node in nodes] == [0, 1, 2]
    assert nodes[1]["section_heading"] == "3. EXPERIMENTS"
    assert nodes[2]["element_type"] == "caption"
    assert nodes[2]["element_id"] == "p2-e2"
