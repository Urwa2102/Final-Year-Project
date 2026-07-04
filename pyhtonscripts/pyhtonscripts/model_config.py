import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PERSON_MODEL = ROOT / "yolo11s (1).onnx"
WEAPON_MODEL = ROOT / "weapon.onnx"

# Fast ONNX export (~200ms on CPU). OpenVINO folder is the slow fallback.
HAZARD_MODELS = [
    Path(r"D:\uni notes\FYP (uni)\.onnx file\fire_smoke.onnx"),
    Path(r"D:\Downloads\fire_smoke.pt"),
    Path(r"D:\Downloads\fire_smoke_openvino_model"),
]

PERSON_CLASS_ID = 0
PERSON_IMG_SIZE = 640
HAZARD_IMG_SIZE = 320
WEAPON_IMG_SIZE = 640

PERSON_CONF = 0.15
PERSON_PREDICT_CONF = 0.10
HAZARD_CONF = 0.35
WEAPON_CONF = 0.35

# Hazard runs most frames (~150ms). Person/weapon run less often (slow @640 on CPU).
PERSON_FRAME_INTERVAL = 8
WEAPON_FRAME_INTERVAL = 20


def resolve_person_model(explicit: str | None = None) -> str:
    if explicit and os.path.exists(explicit):
        return explicit
    if PERSON_MODEL.exists():
        return str(PERSON_MODEL)
    raise FileNotFoundError(f"Person model not found: {PERSON_MODEL}")


def resolve_hazard_model(explicit: str | None = None) -> str:
    if explicit and os.path.exists(explicit):
        return explicit
    for path in HAZARD_MODELS:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        "Fire/smoke model not found. Expected one of: "
        + ", ".join(str(p) for p in HAZARD_MODELS)
    )


def resolve_hazard_img_size(model_path: str) -> int:
    path = Path(model_path)
    if path.suffix.lower() == ".onnx":
        return 320
    if path.suffix.lower() in {".pt", ".pth"}:
        return 320
    return 640


def resolve_weapon_model(explicit: str | None = None) -> str:
    if explicit and os.path.exists(explicit):
        return explicit
    if WEAPON_MODEL.exists():
        return str(WEAPON_MODEL)
    raise FileNotFoundError(f"Weapon model not found: {WEAPON_MODEL}")


def resolve_weapon_img_size(model_path: str) -> int:
    path = Path(model_path)
    if path.suffix.lower() == ".onnx":
        return WEAPON_IMG_SIZE
    if path.suffix.lower() in {".pt", ".pth"}:
        return 320
    return 640
