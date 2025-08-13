from typing import Dict
import io
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm


def export_excel(summary_tables: Dict[str, pd.DataFrame]) -> bytes:
    """Return an Excel file as bytes from named dataframes."""
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        for name, df in summary_tables.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    return bio.getvalue()


def export_pdf(text_blocks: Dict[str, str]) -> bytes:
    """Return a simple PDF as bytes with titled text blocks."""
    bio = io.BytesIO()
    c = canvas.Canvas(bio, pagesize=A4)
    width, height = A4

    y = height - 2 * cm
    for title, text in text_blocks.items():
        c.setFont("Helvetica-Bold", 14)
        c.drawString(2 * cm, y, title)
        y -= 0.8 * cm
        c.setFont("Helvetica", 11)
        for line in text.split("\n"):
            c.drawString(2 * cm, y, line[:110])
            y -= 0.6 * cm
            if y < 2 * cm:
                c.showPage()
                y = height - 2 * cm
        y -= 0.6 * cm
        if y < 2 * cm:
            c.showPage()
            y = height - 2 * cm

    c.save()
    return bio.getvalue() 