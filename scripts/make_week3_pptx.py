"""
Tạo bài thuyết trình Báo cáo Tiến độ Tuần 3 theo template HUST (hust_powerpoint_template_part03.pptx).
Output: PPTK/BAO_CAO_TUAN_3_HUST.pptx
"""
import copy
import sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

sys.stdout.reconfigure(encoding="utf-8")

TPL = r"C:/Users/ADMIN/.gemini/antigravity/brain/27ab6acf-60d6-4fb5-88a5-de0d2346158b/.user_uploaded/media_1794839192820_b1ce599b.pptx"
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
OUT = str(_ROOT / "reports" / "slides" / "BAO_CAO_TUAN_3_HUST.pptx")
FIG = str(_ROOT / "reports" / "figures") + "/"

FONT = "Lato"
RED = RGBColor(0xC0, 0x00, 0x00)
BAR_RED = RGBColor(0xC1, 0x20, 0x37)
GOLD = RGBColor(0xE8, 0xA0, 0x10)
DARK = RGBColor(0x2E, 0x2E, 0x2E)
GRAY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xFB, 0xF0, 0xF1)
ZEBRA = RGBColor(0xF5, 0xF5, 0xF5)
HILITE = RGBColor(0xFD, 0xE3, 0xE6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1E, 0x8E, 0x4E)
AMBER = RGBColor(0xC7, 0x7C, 0x02)

prs = Presentation(TPL)
orig_slides = list(prs.slides)
LAY = {l.name: l for l in prs.slide_layouts}
CONTENT_LAYOUT = LAY["Section Header"]
SIDE_LAYOUT = LAY["Title Only"]


# ----------------------------------------------------------------- helpers
def add_slide_number(slide, layout):
    for ph in layout.placeholders:
        if ph.placeholder_format.idx == 12:
            slide.shapes._spTree.append(copy.deepcopy(ph._element))


def drop_placeholders(slide, keep=(0,)):
    for ph in list(slide.placeholders):
        if ph.placeholder_format.idx not in keep:
            ph._element.getparent().remove(ph._element)


def set_title(slide, text, size=24):
    t = slide.shapes.title
    t.text = text
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = True


def new_content_slide(title):
    s = prs.slides.add_slide(CONTENT_LAYOUT)
    drop_placeholders(s, keep=(0,))
    set_title(s, title)
    add_slide_number(s, CONTENT_LAYOUT)
    return s


def style_run(run, size=14, color=DARK, bold=False, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic


def textbox(slide, x, y, w, h, paras, size=14, color=DARK, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, space_after=4, line_spacing=1.05):
    """paras: list of items; item = str | list of (text, opts) runs | dict(runs=..., size=, align=)"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        opts_p = {}
        if isinstance(item, dict):
            opts_p = item
            runs = item["runs"]
            if "align" in item:
                p.alignment = item["align"]
            if "space_after" in item:
                p.space_after = Pt(item["space_after"])
        elif isinstance(item, str):
            runs = [(item, {})]
        else:
            runs = item
        for text, o in runs:
            r = p.add_run()
            r.text = text
            style_run(r, size=o.get("size", opts_p.get("size", size)), color=o.get("color", color),
                      bold=o.get("bold", False), italic=o.get("italic", False))
    return box


def bullets(slide, x, y, w, h, items, size=14, marker="▪", marker_color=None, space_after=6):
    paras = []
    for it in items:
        if isinstance(it, str):
            runs = [(it, {})]
        else:
            runs = it
        paras.append([(f"{marker}  ", {"color": marker_color or RED, "bold": True})] + runs)
    return textbox(slide, x, y, w, h, paras, size=size, space_after=space_after)


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def shape_text(s, paras, size=14, color=DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, bold=False):
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = [(item, {})] if isinstance(item, str) else item
        for text, o in runs:
            r = p.add_run()
            r.text = text
            style_run(r, size=o.get("size", size), color=o.get("color", color), bold=o.get("bold", bold))


def kpi_card(slide, x, y, w, h, value, label, sub):
    rect(slide, x, y, w, h, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(slide, x, y + 0.12, 0.07, h - 0.24, BAR_RED)
    textbox(slide, x + 0.18, y + 0.08, w - 0.25, h - 0.12, [
        [(value, {"size": 30, "bold": True, "color": RED})],
        [(label, {"size": 13, "bold": True, "color": DARK})],
        [(sub, {"size": 11, "color": GRAY})],
    ], space_after=1)


def table(slide, x, y, w, data, col_w=None, font=11, row_h=0.34, highlight=(), bold_rows=(),
          first_col_left=True, header_font=None):
    rows, cols = len(data), len(data[0])
    gf = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    tbl = gf.table
    # tắt style mặc định để tô màu thủ công
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "0")
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(w * cw / tot)
    for r in range(rows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = ""
            run = p.add_run()
            run.text = str(data[r][c])
            p.alignment = PP_ALIGN.LEFT if (c == 0 and first_col_left) else PP_ALIGN.CENTER
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = BAR_RED
                style_run(run, size=header_font or font, color=WHITE, bold=True)
            elif r in highlight:
                cell.fill.fore_color.rgb = HILITE
                style_run(run, size=font, color=RED, bold=True)
            else:
                cell.fill.fore_color.rgb = ZEBRA if r % 2 == 0 else WHITE
                style_run(run, size=font, color=DARK, bold=(r in bold_rows))
    return gf


def picture_fit(slide, path, x, y, max_w, max_h):
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    px = x + (max_w - w) / 2
    slide.shapes.add_picture(path, Inches(px), Inches(y), Inches(w), Inches(h))
    return y + h


def section_tag(slide, text, x=0.45, y=1.08):
    textbox(slide, x, y, 12.4, 0.4, [[(text, {"size": 16, "bold": True, "color": RED})]])


# ======================================================== 1. COVER (template slide 1 giữ nguyên)
# ======================================================== 2. TITLE (template slide 3)
title_slide = orig_slides[2]
for sh in title_slide.shapes:
    if not sh.has_text_frame:
        continue
    txt = sh.text_frame.text
    if txt.startswith("PRESENTATION"):
        p = sh.text_frame.paragraphs[0]
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = "BÁO CÁO TIẾN ĐỘ TUẦN 3"
        p.runs[0].font.size = Pt(44)
    elif txt.startswith("SUBTITLE"):
        sh.width = Inches(8.2)
        tf = sh.text_frame
        p0 = tf.paragraphs[0]
        for extra in tf.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        for r in p0.runs[1:]:
            r._r.getparent().remove(r._r)
        p0.runs[0].text = "Loss Ablation • Modern Backbones • Multi-Model Ensemble"
        p0.runs[0].font.size = Pt(20)
textbox(title_slide, 0.47, 4.25, 7.6, 1.3, [
    [("Đề tài: ", {"bold": True, "color": DARK}),
     ("Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: "
      "Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA", {"color": DARK})],
    [("Thời gian thực hiện: 16/11/2026  |  GPU: NVIDIA RTX 4050 Laptop (6 GB)", {"color": GRAY, "size": 14})],
], size=16, space_after=8)

# ======================================================== 3. AGENDA
ag = prs.slides.add_slide(SIDE_LAYOUT)
drop_placeholders(ag, keep=(0,))
set_title(ag, "NỘI DUNG BÁO CÁO", size=28)
add_slide_number(ag, SIDE_LAYOUT)
agenda = [
    "Tổng quan tiến độ & kết quả nổi bật Tuần 3",
    "Nhật ký thời gian chạy thực (wall-clock)",
    "Tối ưu hoá pipeline GPU RTX 4050 (6 GB VRAM)",
    "Nghiên cứu cắt lớp hàm mất mát (Loss Ablation)",
    "Đối chuẩn 5 kiến trúc & Multi-Model Ensemble",
    "Phân tích sai số theo phân nhóm giải phẫu – lâm sàng",
    "Kết luận Tuần 3 & Kế hoạch Tuần 4",
]
for i, item in enumerate(agenda):
    yy = 1.45 + i * 0.7
    c = rect(ag, 5.0, yy, 0.5, 0.5, BAR_RED, MSO_SHAPE.OVAL)
    shape_text(c, [[(f"{i + 1:02d}", {"size": 14, "bold": True, "color": WHITE})]])
    textbox(ag, 5.7, yy + 0.04, 7.0, 0.45, [[(item, {"size": 18, "color": DARK})]], anchor=MSO_ANCHOR.MIDDLE)

# ======================================================== 4. TỔNG QUAN
s = new_content_slide("1. TỔNG QUAN TIẾN ĐỘ & KẾT QUẢ NỔI BẬT TUẦN 3")
cards = [
    ("2.6041°", "Val MAE – Ensemble (Weighted)", "↓ 15.9% so với baseline W2 (3.0948°)"),
    ("86.41%", "Tỷ lệ ca sai số ≤ 5°", "Tỷ lệ ≤ 3°: 64.87%  (N = 743)"),
    ("0.9306", "Hệ số xác định R²", "Pearson r = 0.9651 | Bias = +0.032°"),
    ("01:04:16", "Tổng thời gian chạy thực GPU", "00:56:16 → 02:00:32 (3 855.70 s)"),
]
for i, (v, l, sb) in enumerate(cards):
    kpi_card(s, 0.45 + i * 3.13, 1.12, 2.98, 1.42, v, l, sb)
table(s, 0.45, 2.78, 12.43, [
    ["Hạng mục Tuần 3", "Kết quả chính (Validation, N = 743)", "Trạng thái"],
    ["Cắt lớp hàm mất mát: MSE / L1 / Smooth L1 / Wing (ResNet-18)", "Smooth L1 (β = 2°) tốt nhất: MAE 2.8872°", "✔ Hoàn thành"],
    ["Đối chuẩn ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny", "ConvNeXt-Tiny tốt nhất: MAE 2.7541°, ≤5° 84.66%", "✔ Hoàn thành"],
    ["Multi-Model Ensemble 5 kiến trúc (Equal & Weighted)", "Weighted Opt: MAE 2.6041°, R² 0.9306, ≤5° 86.41%", "✔ Hoàn thành"],
    ["Mục tiêu Validation MAE < 2.50°", "Tổng thể 2.60° (thiếu 0.10°); nhóm Straight đạt 2.48°", "▲ Đạt một phần"],
    ["Bảng 3–5, Hình 7–9 (DPI 300), báo cáo chi tiết", "Xuất đủ .csv / .md / .tex + checkpoint & cấu hình Ensemble", "✔ Hoàn thành"],
], col_w=[4.6, 5.6, 1.7], font=13, row_h=0.52, highlight=(4,))

# ======================================================== 5. NHẬT KÝ THỜI GIAN
s = new_content_slide("2. NHẬT KÝ THỜI GIAN CHẠY THỰC (WALL-CLOCK TIMELINE)")
table(s, 0.45, 1.1, 12.43, [
    ["Thử nghiệm", "Nguồn", "Best / Run Ep", "Bắt đầu", "Kết thúc", "Thời gian thực", "s / Epoch"],
    ["Nạp RAM 4 214 ảnh uint8 (592.6 MB)", "Tuần 3", "—", "00:56:16", "00:56:18", "2.02 s", "—"],
    ["resnet18_mse", "Kế thừa W2", "6 / 14", "01:04:55", "01:10:20", "324.01 s (05m24s)", "23.14"],
    ["resnet18_l1", "Mới – W3", "20 / 20", "00:56:18", "01:02:27", "368.40 s (06m08s)", "18.42"],
    ["resnet18_smooth_l1", "Kế thừa W2", "17 / 25", "01:10:20", "01:20:53", "632.77 s (10m33s)", "25.31"],
    ["resnet18_wing", "Mới – W3", "20 / 20", "01:02:27", "01:08:42", "374.70 s (06m15s)", "18.74"],
    ["resnet34_smooth_l1", "Kế thừa W2", "25 / 25", "01:20:53", "01:36:29", "935.63 s (15m36s)", "37.43"],
    ["resnet50_smooth_l1", "Mới – W3", "17 / 18", "01:08:44", "01:24:23", "938.72 s (15m39s)", "52.15"],
    ["efficientnet_v2_s_smooth_l1", "Mới – W3", "15 / 18", "01:24:23", "01:42:47", "1 103.17 s (18m23s)", "61.29"],
    ["convnext_tiny_smooth_l1", "Mới – W3", "16 / 18", "01:42:47", "02:00:30", "1 062.23 s (17m42s)", "59.01"],
    ["Ensemble + Bảng 3–5 + Hình 7–9", "Tuần 3", "—", "02:00:30", "02:00:32", "1.50 s", "—"],
    ["TỔNG THỜI GIAN TUẦN 3", "", "", "00:56:16", "02:00:32", "01h04m16s (3 855.70 s)", ""],
], col_w=[3.6, 1.5, 1.5, 1.2, 1.2, 2.4, 1.1], font=12, row_h=0.37, highlight=(11,))
bullets(s, 0.45, 5.65, 12.4, 0.8, [
    "3 mô hình Tuần 2 được kế thừa trực tiếp (checkpoint + log) → tiết kiệm ≈ 31.5 phút GPU; Tuần 3 chỉ huấn luyện mới 5 mô hình.",
], size=13)

# ======================================================== 6. TỐI ƯU GPU
s = new_content_slide("3. TỐI ƯU HOÁ PIPELINE GPU RTX 4050 (6 GB VRAM)")
section_tag(s, "① Truyền tải uint8 & chuẩn hoá ImageNet trên GPU", x=0.45)
bullets(s, 0.45, 1.55, 5.9, 3.5, [
    [("Dataset trả về tensor ", {}), ("uint8 (1×384×384)", {"bold": True}),
     (": 147 KB/ảnh thay vì 1.77 MB (float32, 3 kênh) → giảm ≈ 12× băng thông PCIe", {})],
    "Mở rộng 3 kênh + chuẩn hoá mean/std thực hiện trực tiếp trên GPU (< 0.1 ms/batch)",
    "Augmentation sáng/tương phản bằng cv2.convertScaleAbs (SIMD C++)",
    [("ResNet-18: ", {"bold": True}), ("23–25 s/epoch (W2) → 16.4–18.0 s/epoch (W3)", {"color": RED, "bold": True})],
], size=14, space_after=10)
textbox(s, 6.75, 1.08, 6.1, 0.4, [[("② Kiểm soát VRAM: batch 16 × tích luỹ gradient 2", {"size": 16, "bold": True, "color": RED})]])
table(s, 6.75, 1.6, 6.1, [
    ["Backbone", "bs=32 VRAM", "bs=32 s/ep*", "bs=16 VRAM", "bs=16 s/ep*"],
    ["ResNet-50", "4 263 MB", "40.2", "2 220 MB", "47.0"],
    ["EfficientNetV2-S", "7 204 MB", "296.8", "3 675 MB", "48.9"],
    ["ConvNeXt-Tiny", "5 770 MB", "186.9", "3 019 MB", "43.1"],
], col_w=[2.0, 1.3, 1.1, 1.3, 1.1], font=12, row_h=0.42, highlight=(2, 3))
textbox(s, 6.75, 3.35, 6.1, 0.4, [[("* Ước lượng từ đo thử 5 batch trên máy; VRAM khả dụng thực tế ≈ 4.96 GB",
                                     {"size": 10, "italic": True, "color": GRAY})]])
bullets(s, 6.75, 3.8, 6.1, 2.2, [
    "Effective batch = 32 được giữ nguyên nhờ grad_accum_steps = 2",
    "Tránh tràn VRAM sang RAM hệ thống (chậm 4–6×) với EfficientNetV2-S / ConvNeXt-Tiny",
    "Không dùng channels_last: chậm hơn ≈ 4× trên cuDNN Windows (đo thực tế)",
    "Giải phóng VRAM (gc + empty_cache) sau mỗi mô hình",
], size=13, space_after=6)
rect(s, 0.45, 5.35, 5.9, 0.95, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
textbox(s, 0.6, 5.42, 5.65, 0.85, [
    [("Kết quả: ", {"bold": True, "color": RED}),
     ("toàn bộ backbone lớn chạy ổn định 48–61 s/epoch, không lỗi OOM, không NaN/Inf trong AMP.", {})],
], size=13, anchor=MSO_ANCHOR.MIDDLE)

# ======================================================== 7. LOSS ABLATION – BẢNG
s = new_content_slide("4. NGHIÊN CỨU CẮT LỚP HÀM MẤT MÁT TRÊN RESNET-18 (BẢNG 3)")
losses = [
    ("MSE", "L = e²", "Phạt bậc hai, nhạy ngoại lai"),
    ("L1 (MAE)", "L = |e|", "Tối ưu trực tiếp MAE"),
    ("Smooth L1 (β = 2°)", "e²/2β  nếu |e| < β\n|e| − β/2  nếu |e| ≥ β", "Mượt quanh 0, kháng ngoại lai"),
    ("Wing (w = 5°, ε = 1°)", "w·ln(1+|e|/ε)  nếu |e| < w\n|e| − C  nếu |e| ≥ w", "Khuếch đại gradient sai số nhỏ"),
]
for i, (n, f, d) in enumerate(losses):
    xx = 0.45 + i * 3.13
    rect(s, xx, 1.1, 2.98, 1.55, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    textbox(s, xx + 0.1, 1.15, 2.8, 1.45, [
        {"runs": [(n, {"bold": True, "color": RED, "size": 15})], "align": PP_ALIGN.CENTER},
        {"runs": [(f, {"size": 12, "color": DARK})], "align": PP_ALIGN.CENTER},
        {"runs": [(d, {"size": 11, "color": GRAY, "italic": True})], "align": PP_ALIGN.CENTER},
    ], space_after=3)
table(s, 0.45, 2.9, 12.43, [
    ["Hàm mất mát", "Best / Run", "MAE (°)", "RMSE (°)", "MedAE (°)", "R²", "≤ 3° (%)", "≤ 5° (%)", "Bias (°)", "Thời gian thực"],
    ["MSE", "6 / 14", "3.0948", "3.9814", "2.5944", "0.9006", "56.66", "81.43", "−0.088", "324.01 s (W2)"],
    ["L1 (MAE)", "20 / 20", "2.9822", "3.7601", "2.5475", "0.9113", "57.87", "83.04", "+0.394", "368.40 s"],
    ["Smooth L1 (β = 2°)", "17 / 25", "2.8872", "3.6557", "2.5056", "0.9162", "59.22", "83.31", "−0.086", "632.77 s (W2)"],
    ["Wing (w = 5°, ε = 1°)", "20 / 20", "3.0109", "3.8801", "2.3925", "0.9056", "57.47", "81.56", "+0.260", "374.70 s"],
], col_w=[2.4, 1.1, 1.0, 1.0, 1.1, 0.9, 1.0, 1.0, 1.0, 1.6], font=13, row_h=0.45, highlight=(3,))
rect(s, 0.45, 5.4, 12.43, 0.85, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
textbox(s, 0.6, 5.45, 12.15, 0.75, [
    [("→ Smooth L1 (β = 2°) ", {"bold": True, "color": RED}),
     ("đạt MAE, RMSE thấp nhất và R² cao nhất, bias ≈ 0 → được chọn làm hàm mất mát chuẩn cho các backbone hiện đại. "
      "Wing Loss có MedAE tốt nhất (2.39°) nhưng phương sai lớn hơn trên ca khó.", {})],
], size=13, anchor=MSO_ANCHOR.MIDDLE)

# ======================================================== 8. HÌNH 7
s = new_content_slide("4. LOSS ABLATION – ĐƯỜNG CONG HỘI TỤ & SO SÁNH (HÌNH 7)")
bottom = picture_fit(s, FIG + "fig7_week3_loss_ablation.png", 0.45, 1.05, 12.43, 4.45)
bullets(s, 0.45, bottom + 0.1, 12.43, 6.4 - bottom - 0.1, [
    "MSE dừng sớm tại epoch 14 (tốt nhất epoch 6) do nhạy cảm với ngoại lai; L1 dao động mạnh epoch 7–9.",
    "Smooth L1 hội tụ ổn định nhất, giữ Val MAE < 3.0° từ epoch 17 trở đi.",
], size=13, space_after=3)

# ======================================================== 9. BACKBONES – BẢNG 4
s = new_content_slide("5. ĐỐI CHUẨN 5 KIẾN TRÚC & MULTI-MODEL ENSEMBLE (BẢNG 4)")
table(s, 0.45, 1.1, 12.43, [
    ["Kiến trúc / Tổ hợp", "Best Ep", "MAE (°)", "RMSE (°)", "MedAE (°)", "R²", "≤ 3° (%)", "≤ 5° (%)", "Bias (°)", "Thời gian thực", "s/Ep"],
    ["ResNet-18 (Smooth L1)", "17", "2.8872", "3.6557", "2.5056", "0.9162", "59.22", "83.31", "−0.086", "632.77 s (W2)", "25.31"],
    ["ResNet-34 (Smooth L1)", "25", "2.8113", "3.6162", "2.2238", "0.9180", "62.18", "83.85", "+0.376", "935.63 s (W2)", "37.43"],
    ["ResNet-50 (Smooth L1)", "17", "2.9308", "3.7087", "2.4154", "0.9138", "58.55", "81.97", "+0.170", "938.72 s", "52.15"],
    ["EfficientNetV2-S (Smooth L1)", "15", "2.8426", "3.5814", "2.4547", "0.9196", "59.89", "84.66", "−0.102", "1 103.17 s", "61.29"],
    ["ConvNeXt-Tiny (Smooth L1)", "16", "2.7541", "3.5769", "2.2206", "0.9198", "62.85", "84.66", "−0.184", "1 062.23 s", "59.01"],
    ["Ensemble (Equal 5-Arch)", "—", "2.6174", "3.3220", "2.1250", "0.9308", "64.60", "86.00", "+0.035", "Inference", "—"],
    ["Ensemble (Weighted Opt)", "—", "2.6041", "3.3273", "2.1460", "0.9306", "64.87", "86.41", "+0.032", "Inference", "—"],
], col_w=[2.9, 0.8, 0.95, 0.95, 1.0, 0.9, 0.95, 0.95, 0.95, 1.6, 0.75], font=12, row_h=0.42,
    highlight=(5, 7), bold_rows=(6,))
bullets(s, 0.45, 4.6, 12.43, 1.8, [
    [("ConvNeXt-Tiny ", {"bold": True}), ("là kiến trúc đơn mạnh nhất (MAE 2.7541°): nhân depthwise 7×7 + LayerNorm nắm bắt "
                                         "ngữ cảnh hình học xa giữa bản đáy C2 và C7.", {})],
    [("ResNet-50 quá khớp nhẹ: ", {"bold": True}), ("Train MAE 1.55° nhưng Val MAE 2.93° (kém ResNet-34).", {})],
    [("Ensemble ", {"bold": True}), ("giảm MAE thêm 0.150° so với mô hình đơn tốt nhất; ngay cả Equal-Weight (không tinh chỉnh) "
                                    "cũng đạt 2.6174° → cải thiện đến từ giảm phương sai.", {})],
], size=13, space_after=5)

# ======================================================== 10. HÌNH 8 + TRỌNG SỐ
s = new_content_slide("5. HÌNH 8 – SO SÁNH KIẾN TRÚC & TRỌNG SỐ ENSEMBLE TỐI ƯU")
bottom = picture_fit(s, FIG + "fig8_week3_backbone_comparison.png", 0.45, 1.02, 12.43, 4.05)
textbox(s, 0.45, bottom + 0.02, 12.43, 0.32, [[("Trọng số tổ hợp lồi tối ưu (SLSQP, Σw = 1, w ≥ 0) – lưu tại ensemble_week3_config.json",
                                               {"size": 12, "bold": True, "color": RED})]])
weights = [("ConvNeXt-Tiny", 34.41), ("ResNet-34", 28.05), ("EffNetV2-S", 14.40), ("ResNet-18", 13.72), ("ResNet-50", 9.41)]
cols = [RGBColor(0xC1, 0x20, 0x37), RGBColor(0xD9, 0x4F, 0x5F), RGBColor(0xE8, 0xA0, 0x10), RGBColor(0x6B, 0x6B, 0x6B), RGBColor(0x9A, 0x9A, 0x9A)]
xx = 0.45
yb = bottom + 0.36
for (n, wv), cl in zip(weights, cols):
    ww = 12.43 * wv / 100.0
    seg = rect(s, xx, yb, ww, 0.62, cl)
    shape_text(seg, [[(n, {"size": 11, "bold": True, "color": WHITE})], [(f"{wv:.1f}%", {"size": 11, "color": WHITE})]])
    xx += ww
textbox(s, 0.45, yb + 0.66, 12.43, 0.35, [[("Bias bù trừ: ResNet-34 +0.38°, ResNet-50 +0.17°  ↔  ConvNeXt −0.18°, EffNetV2-S −0.10°, "
                                           "ResNet-18 −0.09°  ⇒  Ensemble chỉ còn +0.03°", {"size": 12, "color": GRAY, "italic": True})]])

# ======================================================== 11. PHÂN NHÓM – BẢNG 5
s = new_content_slide("6. PHÂN TÍCH SAI SỐ THEO PHÂN NHÓM (BẢNG 5)")
table(s, 0.45, 1.1, 8.0, [
    ["Phân nhóm", "N", "MAE ConvNeXt", "MAE Ensemble", "MedAE Ens.", "Max Err (C → E)", "≤ 5° Ens."],
    ["Toàn bộ Validation", "743", "2.7541", "2.6041", "2.1460", "17.39 → 11.79", "86.41%"],
    ["Straight (cổ thẳng)", "257", "2.6864", "2.4791", "1.9717", "10.15 → 9.89", "85.60%"],
    ["Lordosis (ưỡn cổ)", "264", "2.8547", "2.7053", "2.2525", "17.39 → 10.09", "86.36%"],
    ["S-shaped (chữ S)", "147", "2.6393", "2.5983", "2.0739", "12.16 → 11.79", "87.07%"],
    ["Kyphosis (gù cổ)", "75", "2.8575", "2.6876", "2.5673", "8.68 → 8.61", "88.00%"],
    ["Symptomatic", "721", "2.7368", "2.5769", "2.1384", "17.39 → 11.79", "86.82%"],
    ["Asymptomatic", "22", "3.3205", "3.4971", "3.0896", "9.20 → 9.89", "72.73%"],
], col_w=[2.2, 0.6, 1.2, 1.2, 1.1, 1.5, 1.0], font=12, row_h=0.46, highlight=(2,))
textbox(s, 0.45, 4.85, 8.0, 0.4, [[("Đơn vị: độ (°). C = ConvNeXt-Tiny, E = Ensemble (Weighted Opt).",
                                    {"size": 10, "italic": True, "color": GRAY})]])
rect(s, 8.75, 1.1, 4.13, 5.2, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
textbox(s, 8.9, 1.18, 3.9, 0.4, [[("Nhận xét chính", {"size": 16, "bold": True, "color": RED})]])
bullets(s, 8.9, 1.62, 3.85, 4.6, [
    [("Max Error giảm 32.2%", {"bold": True}), (" (17.39° → 11.79°) nhờ Ensemble.", {})],
    [("Straight đạt MAE 2.48°", {"bold": True}), (" – vượt mục tiêu < 2.50°.", {})],
    [("Kyphosis ≤ 5° đạt 88.0%", {"bold": True}), (", cao nhất trong 4 hình thái; tuy nhiên bias +1.05°.", {})],
    [("Asymptomatic (n = 22)", {"bold": True}), (" sai số cao nhất (3.50°) – nhóm thiểu số 3.6% dữ liệu, cần theo dõi ở Tuần 4.", {})],
], size=13, space_after=9)

# ======================================================== 12. HÌNH 9
s = new_content_slide("6. HÌNH 9 – PARITY PLOT & PHÂN BỐ SAI SỐ THEO HÌNH THÁI")
bottom = picture_fit(s, FIG + "fig9_week3_ensemble_scatter_and_subgroups.png", 0.45, 1.02, 12.43, 4.7)
textbox(s, 0.45, bottom + 0.08, 12.43, 0.5, [[("Điểm dự đoán bám sát đường y = x trên toàn dải [−21°, +60°]; phần lớn nằm trong dải dung sai ±5°. "
                                              "Trung vị sai số mọi nhóm < 3° (đường chấm).", {"size": 13, "color": DARK})]])

# ======================================================== 13. KẾT LUẬN
s = new_content_slide("7. KẾT LUẬN TUẦN 3")
rect(s, 0.45, 1.1, 6.1, 0.5, GREEN)
textbox(s, 0.55, 1.12, 5.9, 0.46, [[("KẾT QUẢ ĐẠT ĐƯỢC", {"size": 16, "bold": True, "color": WHITE})]], anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 0.45, 1.75, 6.1, 4.6, [
    "Hoàn thành 100% hạng mục: Loss Ablation, 3 backbone hiện đại, Ensemble 5 kiến trúc.",
    "Smooth L1 (β = 2°) là hàm mất mát tối ưu cho bài toán hồi quy góc Cobb.",
    "ConvNeXt-Tiny là mô hình đơn tốt nhất: MAE 2.7541°, ≤5° 84.66%.",
    "Ensemble: MAE 2.6041°, R² 0.9306, ≤5° 86.41%, bias ≈ 0 (+0.03°).",
    "Pipeline GPU nhanh hơn 20–27% (ResNet-18), chạy ổn định trên 6 GB VRAM.",
    "Đóng băng checkpoint + trọng số Ensemble cho Tuần 4.",
], size=14, marker="✔", marker_color=GREEN, space_after=8)
rect(s, 6.78, 1.1, 6.1, 0.5, AMBER)
textbox(s, 6.88, 1.12, 5.9, 0.46, [[("HẠN CHẾ & BÀI HỌC", {"size": 16, "bold": True, "color": WHITE})]], anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 6.78, 1.75, 6.1, 4.6, [
    "MAE tổng thể 2.60° chưa đạt mục tiêu < 2.50° (thiếu 0.10°) – gần ngưỡng biến thiên giữa các bác sĩ (~2–3°).",
    "ResNet-50 quá khớp; mô hình lớn hơn không đồng nghĩa tốt hơn với N_train = 3 471.",
    "Wing Loss cải thiện MedAE nhưng không cải thiện MAE/RMSE.",
    "Trọng số Ensemble tối ưu trên tập Val → cần kiểm chứng độc lập trên tập Test.",
    "Nhóm Asymptomatic quá nhỏ (n = 22) để kết luận chắc chắn.",
], size=14, marker="!", marker_color=AMBER, space_after=8)

# ======================================================== 14. KẾ HOẠCH TUẦN 4
s = new_content_slide("8. KẾ HOẠCH TUẦN 4 – ĐÁNH GIÁ ĐỘ TIN CẬY THỐNG KÊ Y SINH")
textbox(s, 0.45, 1.05, 12.43, 0.4, [[("Mục tiêu: ", {"bold": True, "color": RED}),
                                     ("mở khoá duy nhất một lần tập Test độc lập (N = 748) để kiểm định độ tin cậy và tương đồng đo lường AI – bác sĩ.", {})]],
        size=14)
table(s, 0.45, 1.5, 12.43, [
    ["Bước", "Hạng mục", "Phương pháp", "Đầu ra"],
    ["1", "Suy luận trên Test (N = 748)", "ConvNeXt-Tiny, 4 mô hình còn lại, Ensemble Equal & Weighted (trọng số đóng băng)", "test_preds_*.csv, Bảng 6"],
    ["2", "Phân tích Bland-Altman", "Mean Bias, SD, 95% LoA = Bias ± 1.96·SD (kèm 95% CI), Proportional Bias", "Bảng 7, Hình 10"],
    ["3", "ICC & Bootstrap 95% CI", "ICC(2,1), ICC(3,1); Bootstrap 2 000 lần cho MAE, RMSE, R², ICC, ≤5°", "Bảng 7"],
    ["4", "Passing-Bablok / Deming & CED", "Kiểm định slope = 1, intercept = 0; đường cong sai số tích luỹ 1°–10°", "Hình 11"],
    ["5", "Kiểm định phân nhóm & ca khó", "Kruskal-Wallis (4 hình thái), Mann-Whitney U (triệu chứng, giới tính)", "Hình 12, Báo cáo Tuần 4"],
], col_w=[0.6, 2.8, 6.4, 2.6], font=12, row_h=0.5, first_col_left=False)
textbox(s, 0.45, 4.65, 12.43, 0.4, [[("Chỉ tiêu nghiệm thu Tuần 4", {"size": 15, "bold": True, "color": RED})]])
targets = [("ICC(2,1) ≥ 0.90", "Độ tin cậy xuất sắc"), ("|Bias| < 0.50°", "Bland-Altman"),
           ("≤ 5° ≥ 85%", "Trên tập Test độc lập"), ("N = 748", "Không rò rỉ / không tinh chỉnh lại")]
for i, (v, l) in enumerate(targets):
    xx = 0.45 + i * 3.13
    rect(s, xx, 5.1, 2.98, 1.15, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    textbox(s, xx + 0.1, 5.15, 2.78, 1.05, [
        {"runs": [(v, {"size": 20, "bold": True, "color": RED})], "align": PP_ALIGN.CENTER},
        {"runs": [(l, {"size": 12, "color": GRAY})], "align": PP_ALIGN.CENTER},
    ], anchor=MSO_ANCHOR.MIDDLE, space_after=2)

# ======================================================== 15. THANK YOU (template slide 13)
thanks = orig_slides[12]
for sh in thanks.shapes:
    if sh.has_text_frame and "THANK" in sh.text_frame.text:
        p = sh.text_frame.paragraphs[0]
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = "XIN CẢM ƠN!"

# ======================================================== SẮP XẾP & XOÁ SLIDE THỪA
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
n_orig = len(orig_slides)
keep_order = [ids[0], ids[2]] + ids[n_orig:] + [ids[12]]
for sid in ids:
    if sid not in keep_order:
        prs.part.drop_rel(sid.rId)
    sldIdLst.remove(sid)
for sid in keep_order:
    sldIdLst.append(sid)

prs.save(OUT)
print("Saved:", OUT, "| slides:", len(prs.slides))
