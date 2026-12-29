"""Đường dẫn dùng chung, chạy được cả trong repo dự án lẫn trong gói case study đã xuất."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTED = (ROOT / "report").is_dir()
REPORT = ROOT / ("report" if EXPORTED else "reports")
FIGURES = ROOT / "figures" if EXPORTED else ROOT / "reports" / "figures"

# Đường dẫn bổ sung cho nhánh thực nghiệm học sâu CSXA (ưu tiên data/raw/, fallback về vị trí cũ nếu có)
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"


def resolve_raw_path(*parts: str, fallback: tuple[str, ...] | None = None) -> Path:
    """Trả về đường dẫn trong data/raw/ nếu tồn tại, hoặc fallback về vị trí cũ."""
    primary = RAW_DIR.joinpath(*parts)
    if primary.exists() or fallback is None:
        return primary
    alt = ROOT.joinpath(*fallback)
    return alt if alt.exists() else primary


def resolve_ckpt_dir() -> Path:
    """Trả về thư mục chứa trọng số .pth (ưu tiên data/raw/checkpoints/)."""
    raw_ckpt = RAW_DIR / "checkpoints"
    if raw_ckpt.is_dir() and any(raw_ckpt.glob("*.pth")):
        return raw_ckpt
    return OUTPUTS_DIR / "checkpoints"
