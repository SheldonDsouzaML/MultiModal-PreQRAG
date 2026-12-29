from fastapi.testclient import TestClient


def test_health_endpoint(app):
    response = TestClient(app).get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_without_documents_returns_explicit_no_evidence(app):
    response = TestClient(app).post(
        "/api/v1/query",
        json={"question": "What is gradient descent?", "top_k": 3},
    )
    assert response.status_code == 200
    assert response.json()["evidence"] == []
    assert "could not find supporting evidence" in response.json()["answer"].lower()


def test_non_pdf_upload_is_rejected(app):
    response = TestClient(app).post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415



def test_upload_indexes_text_and_image_and_serves_asset(app, tmp_path):
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "This research paper compares model accuracy.")
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 8), False)
    pixmap.clear_with(180)
    page.insert_image(fitz.Rect(72, 100, 100, 128), stream=pixmap.tobytes("png"))
    pdf_bytes = document.tobytes()
    document.close()

    client = TestClient(app)
    uploaded = client.post(
        "/api/v1/documents",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert uploaded.status_code == 201
    payload = uploaded.json()
    assert payload["modality_counts"]["text"] >= 1
    assert payload["modality_counts"]["image"] == 1

    image_chunk = next(
        item for item in app.state.store.get_chunks([payload["document_id"]])
        if item["modality"] == "image"
    )
    asset = client.get("/api/v1/assets/" + image_chunk["asset_path"])
    assert asset.status_code == 200
    assert asset.headers["content-type"].startswith("image/")

    queried = client.post(
        "/api/v1/query",
        json={"question": "What does the research paper compare?", "top_k": 3},
    )
    assert queried.status_code == 200
    assert queried.json()["evidence"]
    assert queried.json()["retrieval_trace"]["returned_evidence"] >= 1



def test_asset_endpoint_rejects_path_traversal(app):
    response = TestClient(app).get("/api/v1/assets/..%2Fsecret.txt")
    assert response.status_code == 404



def test_metrics_endpoint_reports_request_counts_and_latency(app):
    client = TestClient(app)
    client.get("/api/v1/health")
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    assert response.json()["requests"] >= 1
    assert response.json()["average_duration_ms"] >= 0

def test_background_upload_job_completes_and_is_pollable(app):
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "A scalable document ingestion system processes research evidence.")
    pdf_bytes = document.tobytes()
    document.close()

    client = TestClient(app)
    response = client.post(
        "/api/v1/documents/jobs",
        files={"file": ("large-paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    job = client.get(f"/api/v1/documents/jobs/{job_id}")
    assert job.status_code == 200
    payload = job.json()
    assert payload["status"] == "completed"
    assert payload["progress"] == 1.0
    assert payload["result"]["page_count"] == 1
    assert payload["result"]["document_id"]
    assert len(app.state.store.list_documents()) == 1


def test_background_upload_job_rejects_non_pdf(app):
    client = TestClient(app)
    response = client.post(
        "/api/v1/documents/jobs",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 415

