"""Explicit, hash-checked model preparation. Never called during inference."""
import argparse
from pathlib import Path
import shutil
import urllib.request

from stage_cache import fingerprint


ROOT = "https://huggingface.co/"
REC = ROOT + "pitapo/rapidocr/resolve/main/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_"
MODELS = {
    "det.onnx": (ROOT+"SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                 "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
    "rec.onnx": (REC+"mobile_infer.onnx",
                 "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5"),
    "backup.onnx": (REC+"server_infer.onnx",
                    "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a"),
}


def prepare(folder, backup=True):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in MODELS.items():
        if not backup and name == "backup.onnx":
            continue
        path = folder/name
        if path.exists():
            if fingerprint(path) != digest:
                raise ValueError(f"{path} 与默认权重不同，保留现有文件，请指定其他目录")
        else:
            tmp = path.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as f:
                shutil.copyfileobj(response, f)
            if fingerprint(tmp) != digest:
                raise ValueError(f"{tmp} SHA256 不匹配")
            tmp.replace(path)
        print(f"OK {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("models/ocr"))
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()
    prepare(args.dir, not args.no_backup)
