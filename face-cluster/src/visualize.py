"""
Reporting & visualization helpers: writes the JSON report, saves labeled
face crops into per-identity folders, and builds a contact-sheet montage per
cluster so results can be sanity-checked visually at a glance.
"""
import json
import math
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw


def write_report(records: List[Dict], output_dir: Path) -> Path:
    clusters: Dict[str, list] = {}
    for r in records:
        clusters.setdefault(str(r["cluster_id"]), []).append(r)

    payload = {
        "num_faces": len(records),
        "num_clusters": len(clusters),
        "clusters": clusters,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(payload, indent=2))
    return report_path


def save_cluster_crops(records: List[Dict], face_crops: Dict[int, Image.Image], output_dir: Path) -> None:
    for r in records:
        cluster_dir = output_dir / "clusters" / f"cluster_{r['cluster_id']:03d}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        crop = face_crops[r["face_uid"]]
        out_name = (
            f"{r['identity_confidence']:.0f}pct_"
            f"{Path(r['source_file']).stem}_face{r['face_index']}.jpg"
        )
        crop.save(cluster_dir / out_name, quality=95)


def build_montage(images: List[Image.Image], labels: List[str], cols: int = 4, thumb=(160, 160)) -> Image.Image:
    n = len(images)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    pad = 8
    label_h = 22
    cell_w, cell_h = thumb[0] + pad, thumb[1] + pad + label_h

    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)

    for i, (img, label) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        thumb_img = img.copy().resize(thumb)
        x, y = c * cell_w + pad // 2, r * cell_h + pad // 2
        sheet.paste(thumb_img, (x, y))
        draw.text((x, y + thumb[1] + 2), label, fill=(255, 255, 255))

    return sheet
