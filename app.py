from io import BytesIO
import os
from pathlib import Path
import sys

from flask import Flask, jsonify, send_file

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from validation_service import get_single_report_pdf, get_summary_report_pdf


app = Flask(__name__)


@app.get("/reports/summary")
def get_summary_report():
    try:
        pdf_bytes, meta = get_summary_report_pdf()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    response = send_file(
        BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="validation_report.pdf",
    )
    response.headers["X-Report-Type"] = "summary"
    response.headers["X-Report-Count"] = str(meta["report_count"])
    response.headers["X-Overall-Score"] = f'{meta["overall_score"]:.6f}'
    return response


@app.get("/reports/<int:report_number>")
def get_single_report(report_number: int):
    try:
        pdf_bytes, summary = get_single_report_pdf(report_number)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    response = send_file(
        BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"validation_report_{report_number}.pdf",
    )
    response.headers["X-Report-Type"] = "single"
    response.headers["X-Report-Id"] = summary["report_id"]
    response.headers["X-Model-Score"] = f'{summary["ModelScore"]:.6f}'
    return response


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "8000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug, use_reloader=False)
