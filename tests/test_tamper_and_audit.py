"""Comprehensive tests for Feature 1 Document Tampering Detection & SHA-256 Audit Integrity."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, PngImagePlugin
import pymupdf
from sqlalchemy import select, text

from app.models import Application, AuditLog, Document, User
from app.security import hash_password
from app.services.audit import log_audit_event, verify_audit_chain
from app.services.tamper_detection import (
    analyze_document_file,
    check_duplicate_applications,
    check_metadata,
    check_ocr_consistency,
    check_pdf_fonts,
    run_ela,
)
from tests.conftest import extract_csrf, login_as


def _build_pdf_bytes(
    *,
    name: str = "Customer Alice",
    salary: int = 65000,
    tampered: bool = False,
) -> bytes:
    """Create a realistic PDF salary slip (clean or tampered) in memory."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=400)
    page.insert_text((50, 50), "CREDVERIFY PAYROLL SLIP", fontname="helv", fontsize=14)
    page.insert_text((50, 95), "Employee Name:", fontname="helv", fontsize=11)
    page.insert_text((200, 95), name, fontname="helv", fontsize=11)
    page.insert_text((50, 125), "PAN:", fontname="helv", fontsize=11)
    page.insert_text((200, 125), "ABCDE1234F", fontname="helv", fontsize=11)
    page.insert_text((50, 155), "Net Salary:", fontname="helv", fontsize=11)
    page.insert_text(
        (200, 155),
        f"INR {salary:,}",
        fontname="cour" if tampered else "helv",
        fontsize=14.0 if tampered else 11.0,
    )

    if tampered:
        doc.set_metadata(
            {
                "producer": "Adobe Photoshop 2025",
                "creator": "Adobe Photoshop 2025",
                "creationDate": "D:20260110090000+00'00'",
                "modDate": "D:20260118153000+00'00'",
            }
        )
    else:
        doc.set_metadata(
            {
                "producer": "CredVerify Report Engine",
                "creator": "CredVerify HR",
                "creationDate": "D:20260110090000+00'00'",
                "modDate": "D:20260110090000+00'00'",
            }
        )
    data = doc.tobytes()
    doc.close()
    return data


def _build_png_bytes(*, tampered: bool = False) -> bytes:
    """Create a PNG image (clean or with ELA splice + editor metadata) in memory."""
    img = Image.new("RGB", (500, 300), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(15, 15), (485, 285)], outline=(170, 180, 195), width=2)
    draw.text((35, 45), "IDENTITY CARD", fill=(20, 30, 60))
    draw.text((35, 90), "Name: Customer Alice", fill=(20, 20, 20))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=70 if tampered else 90)
    buf.seek(0)
    with Image.open(buf) as reopened:
        final_img = reopened.convert("RGB")

    png_info = PngImagePlugin.PngInfo()
    if tampered:
        splice = Image.new("RGB", (220, 44), color=(255, 255, 255))
        sdraw = ImageDraw.Draw(splice)
        sdraw.rectangle([(0, 0), (219, 43)], outline=(0, 0, 0), width=1)
        sdraw.text((8, 12), "Net Salary: INR 195,000", fill=(0, 0, 0))
        final_img.paste(splice, (180, 160))
        png_info.add_text("Software", "GIMP 2.10")
        png_info.add_text("Creation Time", "2026-01-10T09:00:00")
        png_info.add_text("ModifyDate", "2026-01-15T12:00:00")
    else:
        png_info.add_text("Software", "Epson Scanner")
        png_info.add_text("Creation Time", "2026-01-10T09:00:00")
        png_info.add_text("ModifyDate", "2026-01-10T09:00:00")

    out = BytesIO()
    final_img.save(out, format="PNG", pnginfo=png_info)
    return out.getvalue()


def test_metadata_ela_and_font_checkers(tmp_path: Path):
    """Metadata, ELA heatmap generation, and PDF font checkers distinguish clean vs tampered docs."""
    clean_pdf = tmp_path / "clean.pdf"
    tampered_pdf = tmp_path / "tampered.pdf"
    clean_pdf.write_bytes(_build_pdf_bytes(tampered=False))
    tampered_pdf.write_bytes(_build_pdf_bytes(tampered=True))

    clean_meta = check_metadata(clean_pdf)
    bad_meta = check_metadata(tampered_pdf)
    assert clean_meta["has_editor_tag"] is False
    assert clean_meta["date_anomaly"] is False
    assert bad_meta["has_editor_tag"] is True
    assert bad_meta["date_anomaly"] is True
    assert bad_meta["metadata_score"] > clean_meta["metadata_score"]

    clean_fonts = check_pdf_fonts(clean_pdf)
    bad_fonts = check_pdf_fonts(tampered_pdf)
    assert clean_fonts["font_anomaly_score"] == 0.0
    assert bad_fonts["font_anomaly_score"] >= 35.0
    assert len(bad_fonts["anomalous_snippets"]) >= 1

    clean_png = tmp_path / "clean.png"
    bad_png = tmp_path / "tampered.png"
    clean_png.write_bytes(_build_png_bytes(tampered=False))
    bad_png.write_bytes(_build_png_bytes(tampered=True))

    ela_out = tmp_path / "ela"
    clean_ela = run_ela(clean_png, output_dir=ela_out, save_heatmap=True)
    bad_ela = run_ela(bad_png, output_dir=ela_out, save_heatmap=True)
    assert clean_ela["ela_image_path"] is not None and Path(clean_ela["ela_image_path"]).is_file()
    assert bad_ela["ela_image_path"] is not None and Path(bad_ela["ela_image_path"]).is_file()
    assert bad_ela["ela_max"] > clean_ela["ela_max"]
    assert bad_ela["ela_std"] > clean_ela["ela_std"]


def test_ocr_mismatch_graceful_tesseract_fallback_and_duplicate_matching(
    tmp_path: Path, db_session_factory, seed_users, monkeypatch
):
    """OCR checker flags salary/name mismatch, skips missing Tesseract gracefully, and detects duplicates."""
    tampered_pdf = tmp_path / "inflated_salary.pdf"
    tampered_pdf.write_bytes(_build_pdf_bytes(name="Wrong Person", salary=150000, tampered=True))

    ocr_res = check_ocr_consistency(
        tampered_pdf,
        applicant_data={"full_name": "Customer Alice", "monthly_income": 65000.0},
    )
    assert ocr_res["ocr_mismatch_score"] >= 50.0
    assert len(ocr_res["mismatches"]) == 2
    assert ocr_res["extracted"]["id_number"] == "ABCDE1234F"

    # Simulate missing tesseract on an image file: must not crash
    clean_png = tmp_path / "id.png"
    clean_png.write_bytes(_build_png_bytes(tampered=False))
    monkeypatch.setattr(
        "app.services.tamper_detection.ocr_checker.is_tesseract_available",
        lambda: False,
    )
    img_ocr = check_ocr_consistency(
        clean_png,
        applicant_data={"full_name": "Customer Alice", "monthly_income": 65000.0},
    )
    assert img_ocr["ocr_available"] is False
    assert img_ocr["ocr_mismatch_score"] == 0.0
    assert any("tesseract" in w.lower() for w in img_ocr["warnings"])

    # Duplicate fuzzy matching across existing DB applications
    with db_session_factory() as db:
        existing = Application(
            customer_id=seed_users["alice"].id,
            loan_purpose="Personal",
            amount_requested=200000.0,
            tenure_months=24,
            monthly_income=65000.0,
            employment_type="Salaried",
            years_employed=3.0,
            age=28,
            status="submitted",
            ocr_extracted_json='{"id_number": "ABCDE1234F", "dob": "1995-04-12"}',
        )
        db.add(existing)
        db.commit()

        dups = check_duplicate_applications(
            db,
            application_id=9999,
            applicant_name="Alice Customer",
            applicant_email="alice.alt@credverify.test",
            customer_id=seed_users["bob"].id,
            loan_purpose="Personal",
            amount_requested=200000.0,
            extracted_id_number="ABCDE1234F",
        )
        assert len(dups) == 1
        assert dups[0]["application_id"] == existing.id
        assert dups[0]["confidence"] >= 90.0


def test_scorer_ml_model_loading_and_heuristic_fallback(tmp_path: Path):
    """Scorer uses trained tamper_model.joblib when present and falls back cleanly when absent."""
    clean_pdf = tmp_path / "clean.pdf"
    tampered_pdf = tmp_path / "tampered.pdf"
    clean_pdf.write_bytes(_build_pdf_bytes(name="Customer Alice", salary=65000, tampered=False))
    tampered_pdf.write_bytes(_build_pdf_bytes(name="Customer Alice", salary=160000, tampered=True))

    applicant = {"full_name": "Customer Alice", "monthly_income": 65000.0}

    ml_clean = analyze_document_file(clean_pdf, applicant_data=applicant, save_heatmap=False, use_ml_model=True)
    ml_bad = analyze_document_file(tampered_pdf, applicant_data=applicant, save_heatmap=False, use_ml_model=True)
    assert ml_clean["scoring_mode"] == "ml_model"
    assert ml_clean["routing_decision"] == "CLEAN"
    assert ml_bad["scoring_mode"] == "ml_model"
    assert ml_bad["routing_decision"] == "MANUAL_REVIEW"
    assert ml_bad["tamper_score"] > ml_clean["tamper_score"]

    # Missing model path triggers deterministic heuristic fallback
    missing_model = tmp_path / "nonexistent_tamper_model.joblib"
    fb_bad = analyze_document_file(
        tampered_pdf,
        applicant_data=applicant,
        save_heatmap=False,
        use_ml_model=True,
        model_path=missing_model,
    )
    assert fb_bad["scoring_mode"] == "heuristic_fallback"
    assert fb_bad["routing_decision"] == "MANUAL_REVIEW"
    assert fb_bad["tamper_score"] >= 50.0


def test_audit_hash_chain_verification_and_tamper_detection(
    client, db_session_factory, seed_users
):
    """Admin audit verify detects DB row mutation and rejects non-admin access."""
    with db_session_factory() as db:
        admin = User(
            full_name="System Admin",
            email="admin@credverify.test",
            password_hash=hash_password("Admin@123"),
            role="admin",
        )
        db.add(admin)
        db.flush()

        e1 = log_audit_event(
            db,
            action="document_uploaded",
            actor_id=seed_users["alice"].id,
            entity_type="application",
            entity_id=10,
            payload={"filename": "salary.pdf"},
        )
        e2 = log_audit_event(
            db,
            action="tamper_checked",
            actor_id=seed_users["alice"].id,
            entity_type="application",
            entity_id=10,
            payload={"tamper_score": 12.5, "routing": "CLEAN"},
        )
        db.commit()
        target_id = e1.id
        assert e2.prev_hash == e1.entry_hash
        assert verify_audit_chain(db)["valid"] is True

    # Non-admin (customer & officer) receive 403
    login_as(client, "alice@credverify.test", "Customer@123")
    assert client.get("/admin/audit-log/verify", follow_redirects=False).status_code == 403
    client.get("/logout")

    login_as(client, "officer@credverify.test", "Officer@123")
    assert client.get("/admin/audit-log/verify", follow_redirects=False).status_code == 403
    client.get("/logout")

    # Admin verifies intact chain
    login_as(client, "admin@credverify.test", "Admin@123")
    ok_resp = client.get("/admin/audit-log/verify")
    assert ok_resp.status_code == 200
    ok_json = ok_resp.json()
    assert ok_json["valid"] is True
    assert ok_json["broken_at_id"] is None

    integrity_html = client.get("/admin/integrity")
    assert integrity_html.status_code == 200
    assert "Hash Chain Verified" in integrity_html.text

    # Mutate payload_json directly in SQLite and verify chain break is detected at exact ID
    with db_session_factory() as db:
        db.execute(
            text("UPDATE audit_log SET payload_json = :p WHERE id = :id"),
            {"p": '{"filename":"tampered.pdf"}', "id": target_id},
        )
        db.commit()

    broken_resp = client.get("/admin/audit-log/verify")
    assert broken_resp.status_code == 200
    broken_json = broken_resp.json()
    assert broken_json["valid"] is False
    assert broken_json["broken_at_id"] == target_id


def test_end_to_end_upload_tamper_ela_verification_and_rejection_report(
    client, db_session_factory, seed_users
):
    """End-to-end flow: suspicious upload flags MANUAL_REVIEW, serves ELA heatmap, re-verifies, and shows rejection report."""
    login_as(client, "alice@credverify.test", "Customer@123")
    apply_page = client.get("/apply")
    token = extract_csrf(apply_page.text)

    tampered_pdf = _build_pdf_bytes(name="Customer Alice", salary=165000, tampered=True)
    tampered_png = _build_png_bytes(tampered=True)

    submit_resp = client.post(
        "/apply",
        data={
            "loan_purpose": "Personal",
            "amount_requested": "400000",
            "tenure_months": "24",
            "monthly_income": "65000",
            "employment_type": "Salaried",
            "years_employed": "3.0",
            "age": "28",
            "csrf_token": token,
        },
        files={
            "salary_slip": ("salary_edited.pdf", tampered_pdf, "application/pdf"),
            "id_proof": ("id_edited.png", tampered_png, "image/png"),
        },
        follow_redirects=False,
    )
    assert submit_resp.status_code == 303
    app_id = int(submit_resp.headers["location"].split("/")[-1])

    with db_session_factory() as db:
        app_row = db.get(Application, app_id)
        assert app_row is not None
        assert app_row.tamper_score is not None and app_row.tamper_score >= 50.0
        assert app_row.tamper_status == "manual_review"
        assert app_row.approval_tier == "manager_review"
        assert app_row.priority_score is not None
        docs = db.scalars(select(Document).where(Document.application_id == app_id)).all()
        assert len(docs) == 2
        salary_doc_id = docs[0].id

    # Verification JSON & ELA PNG endpoints work for owning customer
    ver_resp = client.get(f"/applications/{app_id}/verification")
    assert ver_resp.status_code == 200
    ver_json = ver_resp.json()
    assert ver_json["routing_decision"] == "MANUAL_REVIEW"
    assert ver_json["ela_image_url"] is not None

    ela_resp = client.get(f"/documents/{salary_doc_id}/ela")
    assert ela_resp.status_code == 200
    assert ela_resp.headers["content-type"] == "image/png"

    # Officer reviews, triggers manual verify, starts review, and rejects with reason
    client.get("/logout")
    login_as(client, "officer@credverify.test", "Officer@123")
    detail_resp = client.get(f"/officer/applications/{app_id}")
    assert detail_resp.status_code == 200
    assert "Manual Document Review Alert" in detail_resp.text
    assert "Error Level Analysis (ELA) Heatmap" in detail_resp.text
    assert "OCR Extracted vs. Applicant-Entered Fields" in detail_resp.text

    off_token = extract_csrf(detail_resp.text)
    verify_post = client.post(
        f"/documents/{salary_doc_id}/verify?format=json",
        data={"csrf_token": off_token},
    )
    assert verify_post.status_code == 200
    assert verify_post.json()["routing_decision"] == "MANUAL_REVIEW"

    assert (
        client.post(
            f"/officer/applications/{app_id}/review",
            data={"csrf_token": off_token},
            follow_redirects=False,
        ).status_code
        == 303
    )

    detail_review = client.get(f"/officer/applications/{app_id}")
    off_token2 = extract_csrf(detail_review.text)
    assert (
        client.post(
            f"/officer/applications/{app_id}/decision",
            data={
                "decision": "rejected",
                "reason": "Salary slip shows Photoshop metadata and salary mismatch.",
                "csrf_token": off_token2,
            },
            follow_redirects=False,
        ).status_code
        == 303
    )

    # Customer sees combined explainable rejection report including tamper findings
    client.get("/logout")
    login_as(client, "alice@credverify.test", "Customer@123")
    cust_detail = client.get(f"/applications/{app_id}")
    assert cust_detail.status_code == 200
    assert "Document Verification Findings" in cust_detail.text
    assert "Salary slip shows Photoshop metadata" in cust_detail.text
