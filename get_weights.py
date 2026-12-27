from pathlib import Path
from ultralytics.utils.downloads import attempt_download_asset
import shutil

folder = Path(__file__).resolve().parent / "04_weights"
folder.mkdir(exist_ok=True)
for name in ("yolov8n.pt", "yolo11n.pt"):
    if not (folder / name).exists():
        shutil.copyfile(attempt_download_asset(name), folder / name)
