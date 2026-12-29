"""
Tạo bài thuyết trình Báo cáo Tiến độ Tuần 4 theo mẫu template HUST (hust_powerpoint_template_part03.pptx).
Output: PPTK/BAO_CAO_TUAN_4_HUST.pptx (15 slides)
"""
import copy
import sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

sys.stdout.reconfigure(encoding="utf-8")

TPL = r"C:/Users/ADMIN/.gemini/antigravity/brain/27ab6acf-60d6-4fb5-88a5-de0d2346158b/.user_uploaded/media_1794839192820_b1ce599b.pptx"
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
OUT = str(_ROOT / "reports" / "slides" / "BAO_CAO_TUAN_4_HUST.pptx")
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
NAVY = RGBColor(0x1D, 0x35, 0x57)

prs = Presentation(TPL)
orig_slides = list(prs.slides)
LAY = {l.name: l for l in prs.slide_layouts}
CONTENT_LAYOUT = LAY["Section Header"]
SIDE_LAYOUT = LAY["Title Only"]


def add_slide_number(slide, layout):
    for ph in layout.placeholders:
        if ph.placeholder_format.idx == 12:
            slide.shapes._spTree.append(copy.deepcopy(ph._element))


def drop_placeholders(slide, keep=(0,)):
    for ph in list(slide.placeholders):
        if ph.placeholder_format.idx not in keep:
            ph._element.getparent().remove(ph._element)


def set_title(slide, text, size=23):
    t = slide.shapes.title
    t.text = text
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = True


def new_content_slide(title, size=23):
    s = prs.slides.add_slide(CONTENT_LAYOUT)
    drop_placeholders(s, keep=(0,))
    set_title(s, title, size=size)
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


def bullets(slide, x, y, w, h, items, size=13.5, marker="▪", marker_color=None, space_after=5):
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
        [(value, {"size": 29, "bold": True, "color": RED})],
        [(label, {"size": 12.5, "bold": True, "color": DARK})],
        [(sub, {"size": 10.8, "color": GRAY})],
    ], space_after=1)


def table(slide, x, y, w, data, col_w=None, font=11, row_h=0.34, highlight=(), bold_rows=(),
          first_col_left=True, header_font=None):
    rows, cols = len(data), len(data[0])
    gf = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    tbl = gf.table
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
    textbox(slide, x, y, 12.4, 0.38, [[(text, {"size": 15.5, "bold": True, "color": RED})]])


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
        p.runs[0].text = "BÁO CÁO TIẾN ĐỘ TUẦN 4"
        p.runs[0].font.size = Pt(44)
    elif txt.startswith("SUBTITLE"):
        sh.width = Inches(8.3)
        tf = sh.text_frame
        p0 = tf.paragraphs[0]
        for extra in tf.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        for r in p0.runs[1:]:
            r._r.getparent().remove(r._r)
        p0.runs[0].text = "Test Set (N = 748) • Bland-Altman • ICC(2,1) • Passing-Bablok"
        p0.runs[0].font.size = Pt(20)
textbox(title_slide, 0.47, 4.25, 7.6, 1.35, [
    [("Đề tài: ", {"bold": True, "color": DARK}),
     ("Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: "
      "Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA", {"color": DARK})],
    [("Thời gian thực hiện: 17/11/2026 (94.73 s)  |  GPU: NVIDIA RTX 4050 Laptop (6 GB)", {"color": GRAY, "size": 14})],
], size=16, space_after=8)

# ======================================================== 3. AGENDA
ag = prs.slides.add_slide(SIDE_LAYOUT)
drop_placeholders(ag, keep=(0,))
set_title(ag, "NỘI DUNG BÁO CÁO TUẦN 4", size=27)
add_slide_number(ag, SIDE_LAYOUT)
agenda = [
    "Tổng quan tiến độ & chỉ tiêu nghiệm thu Tuần 4",
    "Nhật ký thời gian chạy thực & tốc độ suy luận GPU",
    "Đối chuẩn 12 mô hình & Ensemble trên Tập Test (N = 748)",
    "Độ tin cậy thống kê y sinh: ICC, Lin's CCC, SEM/MDC95 & Bootstrap",
    "Phân tích tương đồng Bland-Altman & Hồi quy Passing-Bablok / Deming",
    "Phân tích 12 phân nhóm giải phẫu – nhân khẩu học & kiểm định giả thuyết",
    "Tổng kết lộ trình Tuần 1–4, Kết luận & Kế hoạch Tuần 5 (XAI)",
]
for i, item in enumerate(agenda):
    yy = 1.45 + i * 0.70
    c = rect(ag, 4.95, yy, 0.5, 0.5, BAR_RED, MSO_SHAPE.OVAL)
    shape_text(c, [[(f"{i + 1:02d}", {"size": 14, "bold": True, "color": WHITE})]])
    textbox(ag, 5.62, yy + 0.04, 7.1, 0.45, [[(item, {"size": 17.2, "color": DARK})]], anchor=MSO_ANCHOR.MIDDLE)

# ======================================================== 4. TỔNG QUAN & CHỈ TIÊU NGHIỆM THU
s = new_content_slide("1. TỔNG QUAN TIẾN ĐỘ & CHỈ TIÊU NGHIỆM THU TUẦN 4")
cards = [
    ("0.9600", "ICC(2,1) – Độ tin cậy Tuyệt vời", "95% CI: [0.954, 0.965] (mục tiêu ≥ 0.90)"),
    ("87.97%", "Tỷ lệ đạt chuẩn lâm sàng ≤ 5°", "95% CI: [85.6%, 90.2%] | ≤ 10°: 99.73%"),
    ("2.5949°", "Test MAE (Weighted + TTA-3)", "MedAE: 2.0749° | Weighted Opt: 2.5966°"),
    ("−0.1809°", "Mean Bias (Weighted Opt)", "95% CI: [−0.42°, +0.06°], p = 0.249"),
]
for i, (v, l, sb) in enumerate(cards):
    kpi_card(s, 0.45 + i * 3.13, 1.10, 2.98, 1.42, v, l, sb)

table(s, 0.45, 2.74, 12.43, [
    ["Chỉ tiêu nghiệm thu Tuần 4", "Ngưỡng mục tiêu", "Kết quả thực tế trên Tập Test (N = 748)", "Đánh giá"],
    ["Bảo toàn tính độc lập Tập Test", "N = 748, không rò rỉ", "Mở khóa đúng 1 lần; giữ nguyên trọng số đóng băng từ W3", "✔ Đạt 100%"],
    ["Độ tin cậy nội lớp ICC(2,1)", "≥ 0.90 (Excellent)", "0.9600 [0.954, 0.965] (Weighted Opt) | 0.9597 (+TTA-3)", "✔ Vượt xa"],
    ["Độ lệch hệ thống Bland-Altman |Bias|", "< 0.50°", "−0.1809° (p = 0.249, không lệch ý nghĩa) | −0.3599° (+TTA-3)", "✔ Vượt mục tiêu"],
    ["Tỷ lệ ca nằm trong dung sai ≤ 5°", "≥ 85.0%", "87.97% [85.6%, 90.2%] (tăng +1.56% so với Validation W3)", "✔ Vượt mục tiêu"],
    ["Đối chiếu phương pháp & Phân nhóm", "Passing-Bablok, B=2000", "Hoàn tất Bảng 6–8, Hình 10–12 (DPI 300) trong 94.73 giây", "✔ Hoàn thành"],
], col_w=[3.3, 1.9, 5.5, 1.7], font=12.5, row_h=0.51, highlight=(2, 4))

# ======================================================== 5. NHẬT KÝ THỜI GIAN & TỐC ĐỘ SUY LUẬN
s = new_content_slide("2. NHẬT KÝ THỜI GIAN CHẠY THỰC & TỐC ĐỘ SUY LUẬN GPU")
section_tag(s, "① Nhật ký thực thi toàn quy trình (23:28:55 → 23:30:29)", x=0.45)
table(s, 0.45, 1.50, 6.0, [
    ["Giai đoạn", "Bắt đầu", "Kết thúc", "Thời gian"],
    ["Bước 1: Nạp RAM 748 ảnh uint8 (105.2 MB)", "23:28:55", "23:28:56", "1.45 s"],
    ["Bước 2: Suy luận 8 mô hình + TTA-3 + Ensemble", "23:28:56", "23:30:17", "81.26 s"],
    ["Bước 3: Thống kê Y sinh + Bootstrap B=2 000", "23:30:17", "23:30:25", "7.81 s"],
    ["Bước 4: Kết xuất 3 biểu đồ DPI 300 (Hình 10–12)", "23:30:25", "23:30:29", "4.20 s"],
    ["TỔNG THỜI GIAN CHẠY THỰC TUẦN 4", "23:28:55", "23:30:29", "94.73 s"],
], col_w=[3.1, 0.95, 0.95, 1.0], font=11.5, row_h=0.43, highlight=(5,))

bullets(s, 0.45, 4.32, 6.0, 1.9, [
    [("Test-Time Augmentation (TTA-3): ", {"bold": True, "color": RED}),
     ("xoay phẳng bảo toàn góc (0°, −3°, +3°) trực tiếp trên GPU trước khi chuẩn hóa ImageNet.", {})],
    "Góc tương đối giữa bản đáy C2 và C7 bất biến tuyệt đối với phép xoay phẳng toàn ảnh.",
    "Toàn bộ 279 378 cặp độ dốc Passing-Bablok và 2 000 vòng lặp Bootstrap chạy xong chỉ trong 7.81 giây.",
], size=12.5, space_after=6)

section_tag(s, "② Tốc độ suy luận trên NVIDIA RTX 4050 (N = 748 ảnh)", x=6.70)
table(s, 6.70, 1.50, 6.18, [
    ["Mô hình / Tổ hợp", "Tổng (748 ảnh)", "Độ trễ (ms/ảnh)", "Thông lượng"],
    ["ResNet-18 (L1 / Smooth L1 / Wing)", "1.17 – 1.18 s", "1.56 – 1.58 ms", "~633 FPS"],
    ["ResNet-34 (Smooth L1)", "1.75 s", "2.34 ms", "~427 FPS"],
    ["ResNet-50 (Smooth L1)", "3.04 s", "4.06 ms", "~246 FPS"],
    ["EfficientNetV2-S (Smooth L1)", "8.61 s", "11.51 ms", "~87 FPS"],
    ["ConvNeXt-Tiny (Smooth L1)", "16.64 s", "22.25 ms", "~45 FPS"],
    ["ConvNeXt-Tiny + TTA-3 (warm GPU)", "9.68 s", "12.95 ms", "~77 FPS"],
    ["Ensemble 5-Arch (Weighted Opt)", "31.21 s", "41.73 ms", "~24 FPS"],
    ["Ensemble 5-Arch (Weighted + TTA-3)", "35.86 s", "47.94 ms", "~21 FPS"],
], col_w=[2.55, 1.25, 1.25, 1.13], font=11.5, row_h=0.43, highlight=(7, 8))

rect(s, 6.70, 5.52, 6.18, 0.72, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.10)
textbox(s, 6.82, 5.56, 5.95, 0.64, [
    [("Ý nghĩa lâm sàng: ", {"bold": True, "color": RED}),
     ("Ngay cả tổ hợp 5 mạng + TTA-3 chỉ mất 47.9 ms/phim (~21 phim/giây), đáp ứng tức thời trong PACS bệnh viện.", {})],
], size=12.2, anchor=MSO_ANCHOR.MIDDLE)

# ======================================================== 6. BẢNG 6 – BENCHMARK TEST N=748
s = new_content_slide("3. ĐỐI CHUẨN 12 CẤU HÌNH TRÊN TẬP TEST ĐỘC LẬP (BẢNG 6, N = 748)")
table(s, 0.45, 1.06, 12.43, [
    ["Kiến trúc / Tổ hợp", "MAE (°)", "RMSE (°)", "MedAE (°)", "R²", "Pearson r", "Lin CCC", "ICC(2,1)", "≤ 3° (%)", "≤ 5° (%)", "Bias (°)", "95% LoA (°)", "ms/img"],
    ["ResNet-18 (MSE)", "3.0754", "3.9249", "2.5381", "0.8970", "0.9477", "0.9472", "0.9472", "57.75", "81.02", "−0.272", "[−7.95, +7.41]", "2.96"],
    ["ResNet-18 (L1)", "2.8959", "3.7393", "2.3403", "0.9065", "0.9523", "0.9515", "0.9516", "60.56", "84.09", "+0.156", "[−7.17, +7.48]", "1.58"],
    ["ResNet-18 (Smooth L1)", "2.9127", "3.7872", "2.4353", "0.9041", "0.9511", "0.9500", "0.9501", "61.50", "82.35", "−0.238", "[−7.65, +7.18]", "1.58"],
    ["ResNet-18 (Wing Loss)", "2.9501", "3.8361", "2.4332", "0.9016", "0.9504", "0.9503", "0.9504", "58.29", "83.02", "+0.164", "[−7.35, +7.68]", "1.56"],
    ["ResNet-34 (Smooth L1)", "2.8556", "3.7180", "2.3134", "0.9076", "0.9532", "0.9503", "0.9504", "61.63", "83.96", "+0.199", "[−7.08, +7.48]", "2.34"],
    ["ResNet-50 (Smooth L1)", "2.8955", "3.7640", "2.3048", "0.9053", "0.9516", "0.9496", "0.9497", "60.43", "81.95", "−0.079", "[−7.46, +7.30]", "4.06"],
    ["EfficientNetV2-S (Smooth L1)", "2.8105", "3.6241", "2.3230", "0.9122", "0.9558", "0.9550", "0.9551", "62.30", "84.36", "−0.365", "[−7.44, +6.71]", "11.51"],
    ["ConvNeXt-Tiny (Smooth L1)", "2.6864", "3.4780", "2.2304", "0.9191", "0.9593", "0.9577", "0.9578", "62.83", "86.36", "−0.419", "[−7.19, +6.35]", "22.25"],
    ["ConvNeXt-Tiny + TTA-3", "2.6740", "3.4684", "2.1908", "0.9196", "0.9597", "0.9581", "0.9581", "63.50", "86.76", "−0.466", "[−7.21, +6.27]", "12.95"],
    ["Ensemble (Equal 5-Arch)", "2.6079", "3.3787", "2.1297", "0.9237", "0.9614", "0.9596", "0.9597", "64.84", "87.70", "−0.180", "[−6.80, +6.44]", "41.73"],
    ["Ensemble (Weighted Opt)", "2.5966", "3.3626", "2.0762", "0.9244", "0.9618", "0.9600", "0.9600", "63.77", "87.97", "−0.181", "[−6.77, +6.40]", "41.73"],
    ["Ensemble (Weighted + TTA-3)", "2.5949", "3.3788", "2.0749", "0.9237", "0.9617", "0.9597", "0.9597", "64.44", "87.97", "−0.360", "[−6.95, +6.23]", "47.94"],
], col_w=[2.55, 0.82, 0.85, 0.88, 0.72, 0.82, 0.78, 0.82, 0.78, 0.78, 0.78, 1.35, 0.72],
    font=10.8, header_font=10.5, row_h=0.335, highlight=(11, 12), bold_rows=(8, 9, 10))

rect(s, 0.45, 5.56, 12.43, 0.72, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.10)
textbox(s, 0.58, 5.60, 12.18, 0.64, [
    [("Khả năng tổng quát hóa xuất sắc (Val → Test): ", {"bold": True, "color": RED}),
     ("ConvNeXt-Tiny giảm MAE từ 2.7541° (Val) xuống 2.6864° (Test); Ensemble Weighted Opt giảm từ 2.6041° xuống 2.5966° "
      "(≤ 5° tăng từ 86.41% lên 87.97%), chứng minh không hề quá khớp trên tập Validation.", {})],
], size=12.2, anchor=MSO_ANCHOR.MIDDLE)

# ======================================================== 7. BẢNG 7 – THỐNG KÊ Y SINH & BOOTSTRAP
s = new_content_slide("4. ĐỘ TIN CẬY THỐNG KÊ Y SINH & BOOTSTRAP 95% CI (BẢNG 7)")
pillars = [
    ("ICC(2,1) & ICC(3,1)", "ANOVA 2 chiều (Shrout & Fleiss)", "Đo độ tương đồng tuyệt đối & nhất quán giữa AI và bác sĩ (≥ 0.90: Tuyệt vời)"),
    ("Lin's CCC (ρc = r · Cb)", "Độ chính xác × Độ chệch", "Kiểm tra đồng thời tương quan tuyến tính (r) và độ trùng khít đường y = x (Cb = 0.998)"),
    ("SEM & MDC95", "Sai số đo chuẩn & Ngưỡng thay đổi", "SEM = 2.38°; MDC95 = 6.59° (tương đương sai số liên quan sát viên của bác sĩ ~3°–5°)"),
    ("Bootstrap B = 2 000", "Khoảng tin cậy phi tham số 95%", "Lấy mẫu có hoàn lại 2 000 lần (seed = 42) cho mọi chỉ số hồi quy & tương đồng"),
]
for i, (t1, t2, t3) in enumerate(pillars):
    xx = 0.45 + i * 3.13
    rect(s, xx, 1.08, 2.98, 1.48, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    textbox(s, xx + 0.08, 1.12, 2.82, 1.40, [
        {"runs": [(t1, {"bold": True, "color": RED, "size": 14})], "align": PP_ALIGN.CENTER},
        {"runs": [(t2, {"bold": True, "color": DARK, "size": 11.2})], "align": PP_ALIGN.CENTER},
        {"runs": [(t3, {"color": GRAY, "size": 10.5, "italic": True})], "align": PP_ALIGN.CENTER},
    ], space_after=2)

table(s, 0.45, 2.74, 12.43, [
    ["Mô hình ứng viên", "MAE [95% CI] (°)", "ICC(2,1) [95% CI]", "Lin CCC [95% CI]", "Bias [95% CI] (°)", "95% LoA (°)", "SEM / MDC95", "PB Slope [95% CI]", "PB Int [95% CI]", "≤ 5° [95% CI] (%)"],
    ["ConvNeXt-Tiny", "2.686 [2.53, 2.86]", "0.9578 [0.951, 0.964]", "0.9577 [0.951, 0.964]", "−0.419 [−0.67, −0.17]", "[−7.19, +6.35]", "2.46° / 6.82°", "0.958 [0.937, 0.979]", "+0.08 [−0.08, +0.25]", "86.36% [83.8, 88.8]"],
    ["ConvNeXt-Tiny + TTA-3", "2.674 [2.52, 2.85]", "0.9581 [0.952, 0.964]", "0.9581 [0.951, 0.964]", "−0.466 [−0.71, −0.22]", "[−7.21, +6.27]", "2.45° / 6.80°", "0.961 [0.940, 0.982]", "+0.02 [−0.21, +0.18]", "86.76% [84.2, 89.2]"],
    ["Ensemble (Equal 5-Arch)", "2.608 [2.46, 2.77]", "0.9597 [0.954, 0.965]", "0.9596 [0.953, 0.966]", "−0.180 [−0.42, +0.06]", "[−6.80, +6.44]", "2.39° / 6.62°", "0.946 [0.925, 0.966]", "+0.36 [+0.16, +0.59]", "87.70% [85.2, 90.1]"],
    ["Ensemble (Weighted Opt)", "2.597 [2.45, 2.76]", "0.9600 [0.954, 0.965]", "0.9600 [0.953, 0.966]", "−0.181 [−0.42, +0.06]", "[−6.77, +6.40]", "2.38° / 6.59°", "0.944 [0.924, 0.965]", "+0.41 [+0.21, +0.62]", "87.97% [85.6, 90.2]"],
    ["Ensemble (Weighted + TTA-3)", "2.595 [2.45, 2.76]", "0.9597 [0.954, 0.965]", "0.9597 [0.953, 0.966]", "−0.360 [−0.60, −0.12]", "[−6.95, +6.23]", "2.39° / 6.62°", "0.946 [0.927, 0.966]", "+0.23 [+0.06, +0.38]", "87.97% [85.6, 90.2]"],
], col_w=[2.1, 1.25, 1.35, 1.35, 1.38, 1.05, 0.98, 1.30, 1.30, 1.35], font=10.5, header_font=10.5, row_h=0.45, highlight=(4, 5))

bullets(s, 0.45, 5.56, 12.43, 0.8, [
    [("So sánh Weighted Opt vs Weighted + TTA-3: ", {"bold": True, "color": RED}),
     ("Weighted Opt chuẩn có ICC(2,1) = 0.9600 cao nhất, LoA hẹp nhất (13.17°) và Bias −0.181° không khác 0 (p = 0.249); "
      "trong khi +TTA-3 đạt MAE (2.5949°), MedAE (2.0749°) và tỷ lệ ≤ 3° (64.44%) tốt nhất.", {})],
], size=12.0, space_after=3)

# ======================================================== 8. HÌNH 10 – BLAND-ALTMAN
s = new_content_slide("5. PHÂN TÍCH TƯƠNG ĐỒNG BLAND-ALTMAN TRÊN TẬP TEST (HÌNH 10)")
bottom = picture_fit(s, FIG + "fig10_week4_bland_altman.png", 0.45, 1.02, 12.43, 4.45)
bullets(s, 0.45, bottom + 0.08, 12.43, 6.4 - bottom - 0.08, [
    "95.05% – 95.19% số ca kiểm thử nằm gọn trong Giới hạn tương đồng 95% LoA ([−6.95°, +6.23°] với +TTA-3 và [−6.77°, +6.40°] với Weighted Opt).",
    "Phân bố sai biệt d = AI − GT đối xứng hình chuông quanh 0° (87.97% nằm trong cửa sổ lâm sàng ±5°; 99.73% nằm trong ±10°).",
], size=12.8, space_after=3)

# ======================================================== 9. HÌNH 11 – PASSING-BABLOK & CED
s = new_content_slide("5. HỒI QUY PASSING-BABLOK / DEMING & ĐƯỜNG CONG CED (HÌNH 11)")
bottom = picture_fit(s, FIG + "fig11_week4_passing_bablok_ced.png", 0.45, 1.02, 12.43, 4.45)
bullets(s, 0.45, bottom + 0.08, 12.43, 6.4 - bottom - 0.08, [
    "Passing-Bablok (trên 279 378 cặp điểm) và Deming Regression bám sát đường đồng nhất y = x trên toàn dải [−35°, +50°].",
    "Hệ số góc ~0.946 – 0.961 (< 1.0 nhẹ) phản ánh hiện tượng co về kỳ vọng trung bình (regression-to-the-mean) ở vùng góc cực biên ít mẫu.",
], size=12.8, space_after=3)

# ======================================================== 10. BẢNG 8 – 12 PHÂN NHÓM & KIỂM ĐỊNH
s = new_content_slide("6. PHÂN TÍCH 12 PHÂN NHÓM & KIỂM ĐỊNH GIẢ THUYẾT (BẢNG 8)")
table(s, 0.45, 1.06, 8.25, [
    ["Nhóm", "Phân nhóm", "N", "MAE (°)", "MedAE (°)", "ICC(2,1)", "Bias (°)", "95% LoA (°)", "≤ 5° (%)"],
    ["Overall", "All Test", "748", "2.5949", "2.0749", "0.9597", "−0.360", "[−6.95, +6.23]", "87.97%"],
    ["Curvature", "Straight", "258", "2.4242", "1.8869", "0.8680", "−0.227", "[−6.34, +5.88]", "90.70%"],
    ["Curvature", "Lordosis", "264", "2.6725", "2.1709", "0.9121", "−0.432", "[−7.10, +6.23]", "84.85%"],
    ["Curvature", "S-shaped", "149", "2.2664", "1.7928", "0.9199", "−0.695", "[−6.16, +4.77]", "92.62%"],
    ["Curvature", "Kyphosis", "77", "3.5364", "3.2273", "0.8353", "+0.091", "[−9.22, +9.41]", "80.52%"],
    ["Clinical", "Symptomatic", "725", "2.5889", "2.0647", "0.9592", "−0.395", "[−6.98, +6.19]", "88.14%"],
    ["Clinical", "Asymptomatic", "23", "2.7827", "2.5653", "0.9718", "+0.735", "[−5.76, +7.23]", "82.61%"],
    ["Gender", "Female", "504", "2.5650", "2.1445", "0.9601", "−0.538", "[−7.07, +6.00]", "89.68%"],
    ["Gender", "Male", "244", "2.6566", "1.9525", "0.9579", "+0.008", "[−6.65, +6.66]", "84.43%"],
    ["Age Group", "<30 yrs", "178", "2.5707", "2.1180", "0.9595", "−0.125", "[−6.50, +6.25]", "86.52%"],
    ["Age Group", "30-44 yrs", "339", "2.5421", "1.9692", "0.9625", "−0.175", "[−6.77, +6.42]", "88.50%"],
    ["Age Group", "45-59 yrs", "141", "2.6653", "2.2494", "0.9302", "−0.722", "[−7.46, +6.02]", "90.07%"],
    ["Age Group", "≥60 yrs", "90", "2.7314", "1.9922", "0.9644", "−0.953", "[−7.60, +5.69]", "85.56%"],
], col_w=[0.95, 1.25, 0.50, 0.78, 0.82, 0.78, 0.75, 1.32, 0.80], font=10.5, header_font=10.2, row_h=0.355, highlight=(1, 4))

rect(s, 8.90, 1.06, 3.98, 5.15, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
textbox(s, 9.05, 1.14, 3.72, 0.38, [[("Kiểm định giả thuyết phân nhóm", {"size": 15, "bold": True, "color": RED})]])
bullets(s, 9.05, 1.56, 3.72, 4.55, [
    [("Giới tính (Female vs Male): ", {"bold": True}),
     ("Mann-Whitney U = 59 815, p = 0.5461 → Không khác biệt ý nghĩa.", {})],
    [("Nhóm tuổi (<30 .. ≥60): ", {"bold": True}),
     ("Kruskal-Wallis H = 0.927, p = 0.8189; Spearman r = +0.020 (p = 0.588) → Bất biến theo tuổi.", {})],
    [("Triệu chứng (Symp vs Asymp): ", {"bold": True}),
     ("Mann-Whitney U = 7 482, p = 0.4020 → Không khác biệt ý nghĩa (ICC Asymp đạt 0.9718).", {})],
    [("Hình thái độ cong (4 nhóm): ", {"bold": True, "color": RED}),
     ("Kruskal-Wallis H = 13.26 (p = 0.0041), ANOVA F = 6.80 (p = 0.0002): S-shaped (2.27°) và Straight (2.42°) rất chính xác; "
      "Kyphosis (3.54°) khó nhất do 2 ca ngoại lai (18.47°, 17.81°).", {})],
], size=12.0, space_after=7)

# ======================================================== 11. HÌNH 12 – SUBGROUPS & FOREST PLOT
s = new_content_slide("6. HÌNH 12 – BOXPLOT HÌNH THÁI & FOREST PLOT 12 PHÂN NHÓM")
bottom = picture_fit(s, FIG + "fig12_week4_test_subgroups_outliers.png", 0.45, 1.02, 12.43, 4.65)
textbox(s, 0.45, bottom + 0.06, 12.43, 0.52, [
    [("Nhận xét: ", {"bold": True, "color": RED}),
     ("Trung vị sai số tuyệt đối của Straight (1.89°), Lordosis (2.17°) và S-shaped (1.79°) đều nằm thấp hơn hẳn ngưỡng nghiêm ngặt 3.0°. "
      "Trên Forest Plot, tâm Mean Bias của mọi phân nhóm đều tập trung sát đường 0°.", {"size": 12.6, "color": DARK})],
])

# ======================================================== 12. TỔNG HỢP LỘ TRÌNH TUẦN 1 -> TUẦN 4
s = new_content_slide("7. TỔNG HỢP TIẾN TRÌNH NGHIÊN CỨU TỪ TUẦN 1 ĐẾN TUẦN 4")
table(s, 0.45, 1.12, 12.43, [
    ["Giai đoạn", "Trọng tâm công việc", "Mô hình / Phương pháp chính", "MAE (°)", "MedAE (°)", "R² / ICC(2,1)", "≤ 5° (%)"],
    ["Tuần 1", "Làm sạch 4 962 ca CSXA & Chia 70/15/15", "EDA, kiểm định phân tầng 4 nhóm độ cong", "—", "—", "p = 1.000 (cân bằng)", "—"],
    ["Tuần 2", "Tiền xử lý CLAHE + Letterbox 384×384", "Baseline 1: ResNet-18 (MSE Loss) – Val", "3.0948", "2.5944", "R² = 0.9006", "81.43%"],
    ["Tuần 2", "Chuyển sang hàm mất mát kháng nhiễu", "Baseline 3: ResNet-34 (Smooth L1) – Val", "2.8113", "2.2238", "R² = 0.9180", "83.85%"],
    ["Tuần 3", "Loss Ablation & Modern Backbones", "Đơn tốt nhất: ConvNeXt-Tiny (Smooth L1) – Val", "2.7541", "2.2206", "R² = 0.9198", "84.66%"],
    ["Tuần 3", "Tổ hợp lồi đa kiến trúc (5-Arch)", "Ensemble (Weighted Opt) – Validation (N = 743)", "2.6041", "2.1460", "R² = 0.9306", "86.41%"],
    ["Tuần 4", "Mở khóa Tập Test độc lập (N = 748)", "Ensemble (Weighted Opt) – Independent Test", "2.5966", "2.0762", "ICC(2,1) = 0.9600", "87.97%"],
    ["Tuần 4", "Tích hợp TTA-3 xoay bất biến góc", "Ensemble (Weighted + TTA-3) – Independent Test", "2.5949", "2.0749", "ICC(2,1) = 0.9597", "87.97%"],
], col_w=[1.1, 3.2, 3.3, 1.0, 1.05, 1.68, 1.1], font=11.8, row_h=0.45, highlight=(6, 7), bold_rows=(4, 5))

steps_bar = [
    ("W2: R18-MSE\n3.095° | 81.4%", RGBColor(0x8D, 0x99, 0xAE)),
    ("W2: R34-SL1\n2.811° | 83.9%", RGBColor(0x45, 0x7B, 0x9D)),
    ("W3: ConvNeXt\n2.754° | 84.7%", RGBColor(0x2A, 0x9D, 0x8F)),
    ("W3: Ens (Val)\n2.604° | 86.4%", RGBColor(0xE0, 0x7A, 0x5F)),
    ("W4: Ens (Test)\n2.595° | 88.0%", BAR_RED),
]
for i, (txt_b, col_b) in enumerate(steps_bar):
    bx = 0.45 + i * 2.52
    b_sh = rect(s, bx, 5.05, 2.38, 1.05, col_b, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.10)
    shape_text(b_sh, [
        [(txt_b.split("\n")[0], {"size": 13, "bold": True, "color": WHITE})],
        [(txt_b.split("\n")[1], {"size": 14, "bold": True, "color": WHITE})],
    ])

# ======================================================== 13. KẾT LUẬN TUẦN 4
s = new_content_slide("7. KẾT LUẬN TUẦN 4")
rect(s, 0.45, 1.10, 6.1, 0.50, GREEN)
textbox(s, 0.55, 1.12, 5.9, 0.46, [[("KẾT QUẢ ĐẠT ĐƯỢC", {"size": 16, "bold": True, "color": WHITE})]], anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 0.45, 1.72, 6.1, 4.6, [
    "Hoàn thành 100% kiểm định độc lập trên Tập Test (N = 748) với thời gian thực 94.73 giây.",
    "ICC(2,1) = 0.9600 [0.954, 0.965] và Lin's CCC = 0.9600 → chứng minh độ tin cậy Tuyệt vời.",
    "87.97% ca đạt ngưỡng lâm sàng ≤ 5°; 99.73% (746/748 ca) đạt ≤ 10°.",
    "Ensemble Weighted Opt chuẩn đạt Bias = −0.1809° (p = 0.249), không có sai lệch hệ thống.",
    "Chứng minh tính công bằng thống kê: sai số không phụ thuộc giới tính (p = 0.546), độ tuổi (p = 0.819) hay triệu chứng (p = 0.402).",
], size=13.5, marker="✔", marker_color=GREEN, space_after=8)

rect(s, 6.78, 1.10, 6.1, 0.50, AMBER)
textbox(s, 6.88, 1.12, 5.9, 0.46, [[("VẤN ĐỀ CẦN GIẢI QUYẾT Ở TUẦN 5", {"size": 16, "bold": True, "color": WHITE})]], anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 6.78, 1.72, 6.1, 4.6, [
    "Nhóm Kyphosis (n = 77) có MAE = 3.54° cao hơn 3 nhóm còn lại và chứa 2 ca ngoại lai (18.47°, 17.81°) → cần mổ xẻ hình ảnh gốc ở Tuần 5.",
    "Passing-Bablok slope = 0.946 (< 1.0 nhẹ) do hiệu ứng co về trung bình (regression dilution) ở các góc gù/ưỡn cực đại.",
    "TTA-3 xoay ±3° giúp giảm MAE/MedAE nhưng đệm đen viền làm dịch nhẹ Bias âm (−0.36°).",
    "Cần trực quan hóa bản đồ nhiệt chú ý (Grad-CAM) để chứng minh mô hình nhìn đúng vào bản đáy C2 và C7.",
], size=13.5, marker="!", marker_color=AMBER, space_after=8)

# ======================================================== 14. KẾ HOẠCH TUẦN 5
s = new_content_slide("8. KẾ HOẠCH TUẦN 5 – GIẢI THÍCH MÔ HÌNH (XAI) & OUTLIER AUDIT", size=22)
textbox(s, 0.45, 1.04, 12.43, 0.38, [
    [("Mục tiêu Tuần 5: ", {"bold": True, "color": RED}),
     ("Kiểm chứng tính minh bạch giải phẫu bằng Grad-CAM / Eigen-CAM và phân tích nguyên nhân lâm sàng các ca sai số biên.", {})],
], size=14)

table(s, 0.45, 1.48, 12.43, [
    ["Bước", "Hạng mục triển khai Tuần 5", "Phương pháp kỹ thuật & Phân tích", "Đầu ra dự kiến"],
    ["1", "Trực quan hóa vùng chú ý giải phẫu (Grad-CAM / Eigen-CAM)",
     "Trích xuất bản đồ kích hoạt lớp cuối trên ConvNeXt-Tiny & ResNet-34 qua 4 nhóm độ cong để xác nhận mạng tập trung đúng vào đốt sống C2–C7",
     "src/xai_week5.py, Hình 13 (Grad-CAM Grid)"],
    ["2", "Phân tích định tính & định lượng các ca ngoại lai (Outlier Audit)",
     "Mổ xẻ Top 10 ca chính xác nhất (< 0.1°) và Top 10 ca sai số lớn nhất (gồm 2 ca Kyphosis 18.47° & 17.81°), đối chiếu độ lệch giữa 5 mô hình thành viên",
     "Bảng 9 (Outlier Audit), Hình 14 (Case Study)"],
    ["3", "Độ bất định dự đoán (Ensemble Epistemic Uncertainty)",
     "Dùng độ lệch chuẩn giữa 5 mô hình thành viên (ensemble std) làm chỉ báo tự động cảnh báo ca khó / mờ đốt sống C7 cho bác sĩ",
     "Bảng 10 & Biểu đồ Uncertainty vs Error"],
    ["4", "Thử nghiệm Hiệu chỉnh Hậu xử lý (Linear Post-hoc Calibration)",
     "Ước lượng hệ số hiệu chỉnh co đuôi trên tập Validation và kiểm chứng độc lập trên tập Test để cải thiện Passing-Bablok Slope về sát 1.00",
     "BAO_CAO_CHI_TIET_TUAN_5.md & Slide W5"],
], col_w=[0.6, 3.1, 6.0, 2.7], font=11.8, row_h=0.58, first_col_left=False)

textbox(s, 0.45, 4.66, 12.43, 0.36, [[("Chỉ tiêu nghiệm thu Tuần 5", {"size": 15, "bold": True, "color": RED})]])
targets5 = [
    ("Grad-CAM C2–C7", "Định vị đúng vùng cột sống cổ"),
    ("Top 10 Outliers", "Giải thích rõ nguyên nhân lâm sàng"),
    ("Uncertainty r > 0.3", "Tương quan với độ lớn sai số"),
    ("PB Slope → ~1.00", "Khử hiệu ứng co đuôi phân phối"),
]
for i, (v, l) in enumerate(targets5):
    xx = 0.45 + i * 3.13
    rect(s, xx, 5.08, 2.98, 1.12, LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.10)
    textbox(s, xx + 0.08, 5.12, 2.82, 1.02, [
        {"runs": [(v, {"size": 18.5, "bold": True, "color": RED})], "align": PP_ALIGN.CENTER},
        {"runs": [(l, {"size": 11.8, "color": GRAY})], "align": PP_ALIGN.CENTER},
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
