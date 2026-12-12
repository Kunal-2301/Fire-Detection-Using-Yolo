import json
import logging
import os
import re
import threading
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from detector.common import ROOT, EngineError, best_per_class, display_path

logger = logging.getLogger(__name__)

SHEET = "Incidents"
COLUMNS = [  # (Excel header, field)
    ("Incident ID", "incident_id"),
    ("Date", "date"),
    ("Time", "time"),
    ("Timestamp", "timestamp"),
    ("Detection Source", "detection_source"),
    ("Camera ID", "camera_id"),
    ("Detection Class", "detection_class"),
    ("Confidence Score", "confidence_score"),
    ("Bounding Box", "bounding_box"),
    ("Alert Status", "alert_status"),
    ("Image Path", "image_path"),
]
COLUMN_WIDTHS = [30, 12, 10, 22, 17, 16, 16, 17, 24, 22, 60]


class IncidentTracker:
    """Tells a new incident apart from a fire that is still burning.

    A class is a new incident on a camera only if it has not been seen there
    for `cooldown` seconds.
    """

    def __init__(self):
        self._last_seen = {}
        self._lock = threading.Lock()

    def new_incidents(self, camera_key, detections, cooldown):
        now = time.monotonic()
        new = []
        with self._lock:
            for detection in best_per_class(detections):
                key = (camera_key, detection["class"])
                last = self._last_seen.get(key)
                if last is None or now - last > cooldown:
                    new.append(detection)
                self._last_seen[key] = now
        return new


class IncidentLog:
    """Incidents stored in an Excel workbook, with evidence images on disk."""

    def __init__(self, excel_path: Path, evidence_dir: Path):
        self.excel_path = excel_path
        self.evidence_dir = evidence_dir
        self._lock = threading.RLock()
        self._pending = []  # rows that could not be written yet (e.g. file open in Excel)
        self._ensure_workbook()

    def _ensure_workbook(self):
        with self._lock:
            if self.excel_path.exists():
                return
            self.excel_path.parent.mkdir(parents=True, exist_ok=True)
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = SHEET
            sheet.append([header for header, _ in COLUMNS])
            for cell, width in zip(sheet[1], COLUMN_WIDTHS):
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="C0392B")
                cell.alignment = Alignment(horizontal="center")
                sheet.column_dimensions[cell.column_letter].width = width
            sheet.freeze_panes = "A2"
            self._save(workbook)

    def _save(self, workbook):
        # write to a temp file first so a crash cannot corrupt the report
        temp = self.excel_path.with_name(f".{self.excel_path.stem}.tmp.xlsx")
        workbook.save(temp)
        os.replace(temp, self.excel_path)

    def save_evidence(self, image, source, camera_id, classes):
        now = datetime.now()
        folder = self.evidence_dir / f"{now:%Y-%m-%d}"
        camera = re.sub(r"[^A-Za-z0-9_-]", "_", camera_id or "upload")
        path = folder / f"{now:%Y%m%d_%H%M%S_%f}_{source.lower()}_{camera}_{'_'.join(classes).lower()}.jpg"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise OSError("cv2.imwrite failed")
        except OSError as error:
            logger.error("Could not save evidence image %s: %s", path, error)
            return None
        return display_path(path)

    def log(self, source, camera_id, detections, status, image_path):
        """Append one row per detection and return the new incident IDs."""
        now = datetime.now()
        incidents = [{
            "incident_id": f"INC-{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
            "date": f"{now:%Y-%m-%d}",
            "time": f"{now:%H:%M:%S}",
            "timestamp": now.isoformat(timespec="seconds"),
            "detection_source": source,
            "camera_id": camera_id or "",
            "detection_class": d["class"],
            "confidence_score": d["confidence"],
            "bounding_box": json.dumps(d["bbox"]),
            "alert_status": status,
            "image_path": image_path or "",
        } for d in detections]

        with self._lock:
            self._pending.extend([[i[field] for _, field in COLUMNS] for i in incidents])
            try:
                self._ensure_workbook()
                workbook = load_workbook(self.excel_path)
                sheet = workbook[SHEET] if SHEET in workbook.sheetnames else workbook.active
                for row in self._pending:
                    sheet.append(row)
                    sheet.cell(row=sheet.max_row, column=8).number_format = "0.00%"
                self._save(workbook)
                self._pending.clear()
            except Exception as error:  # a camera thread must not die because of a file error
                logger.error("Could not write %s (%d rows pending): %s", self.excel_path, len(self._pending), error)

        for incident in incidents:
            logger.warning("Incident %s: %s from %s", incident["incident_id"], incident["detection_class"], source)
        return [i["incident_id"] for i in incidents]

    def _read_all(self):
        with self._lock:
            if not self.excel_path.exists():
                return []
            workbook = load_workbook(self.excel_path, read_only=True)
            try:
                sheet = workbook[SHEET] if SHEET in workbook.sheetnames else workbook.active
                rows = sheet.iter_rows(values_only=True)
                headers = [str(v).strip() if v is not None else "" for v in next(rows, [])]
                fields = dict(COLUMNS)
                incidents = []
                for row in rows:
                    if not row or row[0] in (None, ""):
                        continue
                    record = {fields[h]: v for h, v in zip(headers, row) if h in fields}
                    try:
                        box = record.get("bounding_box") or "[0, 0, 0, 0]"
                        record["bounding_box"] = json.loads(box) if isinstance(box, str) else box
                        record["camera_id"] = str(record["camera_id"]) if record.get("camera_id") else None
                        record["image_path"] = str(record["image_path"]) if record.get("image_path") else None
                        record["confidence_score"] = float(record["confidence_score"])
                        for key in ("incident_id", "date", "time", "timestamp"):
                            record[key] = str(record[key])
                    except (ValueError, TypeError, KeyError):
                        continue  # skip rows that were edited by hand
                    incidents.append(record)
                return incidents
            finally:
                workbook.close()

    def query(self, limit=None, source=None, detection_class=None, start_date=None, end_date=None):
        """Incidents, newest first. Dates are YYYY-MM-DD strings (inclusive)."""
        incidents = self._read_all()
        if source:
            incidents = [i for i in incidents if i["detection_source"].lower() == source.lower()]
        if detection_class:
            incidents = [i for i in incidents if i["detection_class"].lower() == detection_class.lower()]
        if start_date:
            incidents = [i for i in incidents if i["date"][:10] >= str(start_date)]
        if end_date:
            incidents = [i for i in incidents if i["date"][:10] <= str(end_date)]
        incidents.sort(key=lambda i: i["timestamp"], reverse=True)
        return incidents[:limit] if limit else incidents

    def stats(self):
        incidents = self.query()
        classes = Counter(i["detection_class"] for i in incidents)
        return {
            "total_incidents": len(incidents),
            "fire_incidents": classes.get("Fire", 0),
            "smoke_incidents": classes.get("Smoke", 0),
            "by_source": dict(Counter(i["detection_source"] for i in incidents)),
            "by_date": dict(sorted(Counter(i["date"] for i in incidents).items())),
            "latest_incident": incidents[0] if incidents else None,
        }

    def export_bytes(self):
        with self._lock:
            self._ensure_workbook()
            return self.excel_path.read_bytes()

    def evidence_bytes(self, incident_id):
        incident = next((i for i in self._read_all() if i["incident_id"] == incident_id), None)
        if incident is None:
            raise EngineError(f"Incident '{incident_id}' not found.")
        path = Path(incident["image_path"]) if incident["image_path"] else None
        if path is not None and not path.is_absolute():
            path = ROOT / path
        # the workbook can be edited by hand: only ever read files from the evidence folder
        if path is None or not path.resolve().is_relative_to(self.evidence_dir.resolve()) or not path.is_file():
            raise EngineError(f"No evidence image saved for incident '{incident_id}'.")
        return path.read_bytes()
