"""Rebuild both HUST PowerPoints from the saved template and CSXA results.

Run python -B scripts/polish_final_pptx.py from any folder. The template
preserves the native master, tables, charts, typography and X-ray panels.
Content follows BAO_CAO_FULL_8_TUAN_CSXA.docx chapters 1–8. Numerical
discrepancies are resolved using the corresponding exported CSV results.
"""
from pathlib import Path
from copy import deepcopy
import json
import os
import posixpath
import sys
import tempfile
import zipfile
from lxml import etree as ET

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "reports" / "TongKet"
OUT = DIR / "Bao_cao_tong_ket_8tuan_HUST.pptx"
ALT = OUT.with_name(OUT.stem + "_da_sua.pptx")
TEMPLATE = DIR / "backup_before_rubric" / OUT.name
DATA = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "src"))

TITLE_LINES = (
    "Phân tích hồi quy học sâu, đánh giá độ đồng thuận",
    "thống kê trong ước lượng góc Cobb C2–C7 và",
    "phân loại hình thái cột sống cổ trên bộ dữ liệu CSXA",
)
TITLE = " ".join(TITLE_LINES)

# Each key addresses an existing shape in the original HUST template.
# A pipe separates the red lead-in from the rest of a paragraph.
TEXT = {1: {3: 'Phân tích hồi quy học sâu, đánh giá độ đồng thuận\n'
        'thống kê trong ước lượng góc Cobb C2–C7 và\n'
        'phân loại hình thái cột sống cổ trên bộ dữ liệu CSXA',
     4: 'Phương pháp thống kê dữ liệu y sinh\nBáo cáo tổng kết học phần, tuần 8–15',
     10: 'Sinh viên  |Phạm Tuấn Dũng   (MSSV 202414489)\nGiảng viên hướng dẫn  |TS. Trần Anh Vũ'},
 2: {2: 'KẾT QUẢ TRÊN 748 PHIM KIỂM THỬ',
     5: 'Ước lượng góc Cobb C2–C7',
     7: 'So với ResNet-18, mô hình thác giảm sai số tuyệt đối trung bình từ 3,075° xuống 2,118°.',
     10: 'Sai số tuyệt đối trung bình\nKTC 95% từ 1,975° đến 2,265°',
     12: '0,957°',
     13: 'Mức giảm MAE (31,1%)\nKTC 95% từ 0,796° đến 1,116°',
     16: '699/748 phim có sai số ≤ 5°, tăng 93 phim so với ResNet-18',
     19: 'Hệ số tương quan nội lớp ICC(2,1) giữa dự đoán và góc tham chiếu',
     21: '83,02%',
     22: 'Phân loại đúng 621 trong 748 phim thuộc bốn nhóm hình thái.',
     32: 'Nghiên cứu dùng ngưỡng sai số tuyệt đối 5° để so sánh hai mô hình trên cùng một tập kiểm thử nội bộ.'},
 3: {2: 'VÌ SAO CẦN XÉT THÊM HÌNH THÁI CỘT SỐNG?',
     5: 'Hai đoạn cong ngược chiều có thể cho góc Cobb gần bằng 0°, tương tự cột sống thẳng.',
     7: 'Đo góc từ ảnh',
     8: 'Radimský và cộng sự (2026) dùng U-Net để phân đoạn đốt sống trên CSXA, đạt MAE 2,447°. Bóng vai có thể che bờ '
        'dưới C7.',
     10: 'Phân loại hình thái',
     11: 'Kannan và cộng sự phân loại có hoặc không có thoái hóa. Bài toán ở đây là phân biệt bốn hình thái, kể cả cổ '
         'thẳng và chữ S.',
     13: 'Hai câu hỏi của đồ án',
     14: 'Phóng đại vùng cổ có giúp đo góc chính xác hơn? Vị trí C3–C6 có giúp nhận ra đường cong chữ S khi góc Cobb '
         'gần 0°?',
     16: 'Để trả lời hai câu hỏi này, |em so sánh sai số trên cùng 748 phim và huấn luyện lại bộ phân loại sau khi bỏ '
         'từng nhóm đặc trưng.'},
 4: {2: 'DỮ LIỆU X-QUANG CỘT SỐNG CỔ CSXA',
     5: 'Ran và cộng sự (2024) công bố dữ liệu từ Bệnh viện Dongzhimen, Bắc Kinh, trên Scientific Data.',
     7: 'Bảng nhãn Excel',
     8: 'Bảng dữ liệu có 126 cột, gồm tuổi, giới, tình trạng bệnh, hình thái và góc Cobb C2–C7.',
     10: 'Ảnh X-quang (đuôi .png)',
     11: '4.963 phim cổ nghiêng có kích thước trung bình 571 × 739 px (rộng × cao).',
     13: 'Tọa độ mốc (JSON)',
     14: 'Mỗi phim có 3 mốc ở C2 và 4 mốc tại mỗi đốt từ C3 đến C7, tổng cộng 23 mốc.',
     16: 'Góc Cobb C2–C7 = α₂ − α₇. |Hai góc α biểu thị độ nghiêng của bờ dưới C2 và C7. Chênh lệch lớn nhất so với '
         'nhãn đã làm tròn là 0,005°.',
     18: 'Trong 4.962 ca phân tích, |35,5% thuộc nhóm ưỡn cổ, 34,5% cổ thẳng, 19,8% cong chữ S và 10,2% gù cổ.'},
 5: {2: 'CHỌN MẪU VÀ PHÂN CHIA DỮ LIỆU',
     5: 'Trong 5.000 dòng dữ liệu có 37 dòng trống. Em loại thêm P_0799 vì thiếu nhãn bệnh lý, còn 4.962 ca.',
     15: 'Phân tầng theo hình thái |giúp duy trì tỷ lệ bốn nhóm ở cả ba tập. Mỗi mã hồ sơ và mỗi tên ảnh chỉ xuất hiện '
         'trong một tập.\n'
         'Tuổi, giới, bệnh lý và góc Cobb |chưa cho thấy khác biệt có ý nghĩa thống kê giữa các tập (p từ 0,095 đến '
         '0,971).',
     17: 'Phân bố góc Cobb ở bốn nhóm hình thái (n = 4.962)'},
 6: {2: 'TỪ ẢNH X-QUANG ĐẾN 26 ĐẶC TRƯNG HÌNH HỌC',
     5: 'Mô hình xác định vị trí cột sống trên toàn ảnh rồi đo chi tiết trên vùng cổ phóng đại.',
     7: '1. Giữ nguyên tỷ lệ ảnh',
     8: 'Thu phóng đồng đều và đệm viền đến 384 × 384 px để bảo toàn góc giữa hai đốt sống.',
     10: '2. Làm rõ bờ đốt sống',
     11: 'Cắt vùng cổ từ ảnh gốc theo vị trí dự đoán, sau đó tăng tương phản cục bộ bằng CLAHE.',
     13: '3. Tăng trọng số cho góc ít gặp',
     14: 'Khi huấn luyện, phương pháp làm mượt phân bố nhãn (LDS) tăng trọng số cho các ca gù hoặc ưỡn nhiều.',
     16: '4. Mô tả đường cong',
     17: 'Em chia 26 biến thành 6 nhóm gồm góc C2–C7, góc C2–C6, độ nghiêng, góc liên đốt, cung vùng và độ lệch dây '
         'cung.',
     19: 'Để chọn đặc trưng, |em thử bỏ từng nhóm biến rồi huấn luyện lại và so sánh F1 của lớp chữ S.'},
 7: {2: 'HỒI QUY TRÊN TOÀN ẢNH',
     5: 'Em chọn ResNet-18 làm mốc so sánh vì mạng gọn và có thể dự đoán góc trực tiếp từ ảnh.',
     7: 'Chọn hàm mất mát',
     8: 'Với ResNet-18, Smooth L1 cho MAE thẩm định thấp nhất trong bốn hàm thử nghiệm (2,887°).',
     10: 'Vì sao kết hợp năm mạng?',
     11: 'Các mạng có thể dự đoán lệch theo hai hướng trái nhau. Trên tập kiểm thử, MAE của ConvNeXt-Tiny là 2,686°, '
         'của tổ hợp là 2,595°.',
     13: 'Kiểm tra sai lệch',
     14: 'Phân tích Bland–Altman cho thấy sai lệch thay đổi theo độ lớn của góc (p < 0,0001).',
     16: 'Ở các góc lớn, |mô hình có xu hướng dự đoán gần 0° hơn giá trị tham chiếu. Vì vậy, bước tiếp theo là xác '
         'định mốc ở từng đốt sống trước khi tính góc.'},
 8: {2: 'TỪ HỒI QUY TOÀN ẢNH ĐẾN PHÓNG ĐẠI VÙNG CỔ',
     5: 'MAE (°) trên 748 phim kiểm thử. Em phóng đại vùng cổ để định vị rõ hơn bờ dưới C7.',
     8: 'Tuần 13. Định vị 23 mốc',
     9: 'AnatFPN định vị mốc trên lưới 96 × 96. Tổ hợp lai đạt MAE 2,310°. ',
     11: 'Tuần 14. Phóng đại vùng cổ',
     12: 'Trên lưới 192 × 192, hai mạng ZoomFPN đạt MAE 2,119°. Tổ hợp cuối đạt 2,118°.',
     14: 'Tuần 15. Phân loại hình thái',
     15: 'Em kết hợp dự đoán từ ảnh với 26 biến hình học để nhận ra các đoạn cong ngược chiều.'},
 9: {2: 'SO SÁNH SAI SỐ TRÊN TỪNG CẶP DỰ ĐOÁN',
     5: 'Mỗi mô hình được so với hàng cuối. KTC 95% dựa trên 2.000 lần lấy mẫu lại theo cặp. Cột cuối dùng kiểm định '
        'Wilcoxon.',
     8: 'So với ResNet-18, |thêm 112 phim đạt ngưỡng 5° và 19 phim mất ngưỡng, tăng ròng 93 phim (McNemar p = 3,11 × '
        '10⁻¹⁷).\n'
        'So với Dual-ZoomFPN, |MAE chỉ giảm 0,001° (KTC 95% từ −0,026° đến 0,030°).'},
 10: {2: 'ĐỘ ĐỒNG THUẬN GIỮA DỰ ĐOÁN VÀ GÓC THAM CHIẾU',
      5: 'Độ chệch trung bình chỉ −0,119°, nhưng hai phim có sai lệch trên 20°.',
      19: 'Giới hạn đồng thuận 95%',
      20: 'Khoảng từ −5,84° đến +5,60° vẫn vượt ngưỡng ±5° mà nghiên cứu lựa chọn.',
      22: 'Chưa phát hiện sai lệch tỷ lệ (p = 0,181)',
      23: 'Hệ số góc Passing–Bablok là 0,994 (KTC 95% từ 0,978 đến 1,010). Chưa thể kết luận hai cách đo tương đương.'},
 11: {2: 'ĐỐI CHIẾU VỚI CÁC NGHIÊN CỨU ĐÃ CÔNG BỐ',
      5: 'Trên CSXA, MAE của mô hình thác là 2,118°, thấp hơn 0,329° so với kết quả của Radimský.',
      8: 'Phóng đại vùng cổ có thể giúp định vị C7. |Cần thử trên cùng tập phim để biết cách này có giải thích được '
         'chênh lệch MAE hay không.'},
 12: {2: 'ĐỘ CHÍNH XÁC KHI ĐỊNH VỊ 23 MỐC GIẢI PHẪU',
      5: 'Khi phóng đại vùng cổ, sai số trung bình của 23 mốc giảm từ 1,403 xuống 1,158 px trên ảnh 384 × 384.',
      9: 'Sai số trung bình',
      12: 'Sai số trung vị',
      14: '3,48°',
      15: 'MAE dùng C2–C6',
      18: 'MAE dùng C2–C7',
      19: 'Có thể dùng C6 thay cho C7 không?\n'
          'Trong 374 phim có độ rõ C7 thấp, |mô hình C2–C7 sau hiệu chỉnh vẫn có sai số thấp hơn.'},
 13: {2: 'PHÂN LOẠI BỐN HÌNH THÁI CỘT SỐNG CỔ',
      5: 'Em kết hợp dự đoán của CNN với 26 đặc trưng hình học. F1 chữ S tăng từ 12,15% khi chỉ dùng góc Cobb lên '
         '62,27%.',
      13: '62,27%',
      14: 'F1 của lớp chữ S',
      16: '26',
      17: 'Đặc trưng hình học',
      20: 'Trong 149 phim chữ S, |mô hình nhận đúng 85 phim, nhầm 34 phim với cổ thẳng, 28 phim với ưỡn cổ và 2 phim '
          'với gù cổ.'},
 14: {2: 'SAI SỐ THEO NHÓM VÀ MÔ PHỎNG ĐỌC LẠI',
      5: 'MAE giảm ở cả 14 phân nhóm so với tuần 11. Nhóm gù cổ vẫn có sai số lớn nhất.',
      7: 'Nhóm gù cổ |có MAE 3,029°. Khoảng dự đoán 95% chứa góc tham chiếu ở 70/77 phim (90,91%).\n'
         'Sau hiệu chỉnh Passing–Bablok, |MAE toàn mẫu là 2,142°.\n'
         'Nếu tách 187 phim |có khoảng dự đoán rộng nhất để đọc lại, 561 phim còn lại có MAE 1,980°. Trong đó, 532 '
         'phim (94,83%) đạt ngưỡng 5°.'},
 15: {2: 'SAI SỐ KHI THAY ĐỔI ĐIỀU KIỆN ẢNH',
      5: 'MAE trung bình qua 10 điều kiện gồm ảnh gốc và 9 biến đổi mô phỏng. Mỗi điều kiện có 748 phim.',
      7: '2,22°',
      8: 'MAE mô hình thác',
      10: '2,85°',
      11: 'MAE toàn ảnh',
      14: 'Khi xoay ±10°',
      16: '+0,643°',
      17: 'Nhiễu Gaussian σ = 15',
      20: 'Mô hình thác có MAE thấp hơn |ConvNeXt-Tiny trong cả 10 điều kiện.\n'
          'Nhiễu Gaussian mạnh |làm sai số tăng nhiều nhất so với ảnh gốc.'},
 16: {2: 'MÔ HÌNH TẬP TRUNG VÀO VÙNG NÀO TRÊN PHIM?',
      5: 'Bản đồ LayerCAM và Eigen-CAM của bốn hình thái cột sống cổ',
      7: 'Vùng C2–C7 |chỉ chiếm 14,17% diện tích ảnh.\n'
         'Trên 99,60% số phim, |điểm sáng nhất của bản đồ LayerCAM nằm trong vùng C2–C7.\n'
         'Tuy vậy, |vùng này chỉ chiếm 49,47% tổng cường độ bản đồ. Các chi tiết bên ngoài cột sống vẫn có thể ảnh '
         'hưởng đến dự đoán.'},
 17: {2: 'ĐÓNG GÓP CỦA CÁC NHÁNH MÔ HÌNH',
      5: 'Hai nhánh phóng đại vùng cổ chiếm 72,6% tổng giá trị SHAP tuyệt đối trong mô hình đo góc.',
      8: 'Khi bỏ cả hai nhánh phóng đại |và tối ưu lại trọng số, MAE tăng từ 2,118° lên 2,308°.\n'
         'Ở bài toán phân loại, |cả năm biến có giá trị SHAP tuyệt đối trung bình cao nhất trong hồi quy logistic đều '
         'thuộc nhóm dây cung.'},
 18: {2: 'VAI TRÒ CỦA CÁC ĐẶC TRƯNG DÂY CUNG',
      5: 'Độ chính xác (%) trên 748 phim kiểm thử sau mỗi lần bỏ biến và huấn luyện lại HGB và MLP trên 3.471 ca.',
      7: 'Hồi quy logistic (80,88%) |xếp C5 đầu bảng theo SHAP tuyệt đối trung bình (1,9438). Riêng lớp chữ S, C4 đứng '
         'đầu (1,2839).\n'
         'HGB và MLP đủ 26 biến |đạt độ chính xác 82,62% và F1 chữ S 61,48%.\n'
         'Bỏ nhóm dây cung G6, |F1 chữ S còn 44,26%. Chỉ giữ hai biến góc C2–C7, F1 còn 17,82%.\n'
         'Bỏ nhóm cung vùng G5, |độ chính xác tăng lên 83,29%. Cần kiểm tra lại trên mẫu mới.'},
 19: {2: 'KẾT LUẬN VÀ GIỚI HẠN NGHIÊN CỨU',
      5: 'Mô hình thác giảm MAE 31,1% so với ResNet-18. Bộ phân loại nhận đúng 621/748 phim, trong đó có 85/149 phim '
         'chữ S.',
      7: 'Sai số trên từng phim',
      8: '49 trong 748 phim vẫn có sai số trên 5°. Hai phim lệch hơn 20°.',
      10: 'Mô phỏng đọc lại',
      11: 'Tỷ lệ 94,83% chỉ áp dụng cho 561 phim giữ lại. Chưa có kết quả của bác sĩ cho 187 phim tách ra.',
      13: 'Độ phủ ở nhóm gù cổ',
      14: 'Khoảng dự đoán 95% đạt độ phủ 96,52% toàn mẫu nhưng chỉ đạt 90,91% ở nhóm gù cổ.',
      16: 'Giới hạn của tập kiểm thử',
      17: 'Việc nhiều lần xem lại sai số trên cùng 748 phim có thể ảnh hưởng đến lựa chọn mô hình.',
      19: 'Bước tiếp theo là kiểm tra trên phim từ cơ sở khác, ưu tiên các ca gù và chữ S, với hai bác sĩ đọc độc '
          'lập.'},
 20: {2: 'TỶ LỆ ĐÓNG GÓP CÁ NHÂN',
      5: 'Phạm Tuấn Dũng   •   MSSV 202414489',
      7: 'Chuẩn bị dữ liệu',
      8: 'Em đối chiếu ảnh với bảng nhãn, kiểm tra lại góc Cobb từ 23 mốc và chia dữ liệu theo hình thái.',
      10: 'Xây dựng mô hình',
      11: 'Em huấn luyện các mạng hồi quy, định vị mốc và phân loại bốn hình thái cột sống cổ.',
      13: 'Đánh giá kết quả',
      14: 'Em so sánh sai số trên từng phim, đánh giá độ đồng thuận và kiểm tra các ca có sai lệch lớn.',
      16: 'Giải thích và báo cáo',
      17: 'Em phân tích SHAP, huấn luyện lại sau khi bỏ từng nhóm biến, lập biểu đồ và viết báo cáo.',
      19: 'Phạm Tuấn Dũng thực hiện 100% khối lượng bài tập lớn cá nhân.'},
 21: {4: 'Em kính mời quý thầy cô góp ý.'}}

CELLS = {9: {(0, 5): 'ΔMAE (°) và p', (4, 5): '+0,001° (0,9936)', (5, 5): 'Mốc so sánh'},
 11: {(1, 3): 'MAE của đồ án thấp hơn 13,4%. Chưa xác nhận hai tập kiểm thử trùng nhau.',
      (2, 3): 'MAE của đồ án thấp hơn 1,182°. Dữ liệu và cách chia mẫu khác nhau.',
      (3, 2): 'CMAE 2,99°',
      (3, 3): 'Chỉ số CMAE khác MAE. Các nghiên cứu có độ không đồng nhất cao (I² = 94%).',
      (4, 3): 'Trung vị của đồ án là 1,568° trên tập nội bộ.',
      (5, 3): 'Phát hiện thoái hóa khác với phân loại bốn hình thái (83,02%).'}}

NOTES = [
    'Em kính chào quý thầy cô. Em là Phạm Tuấn Dũng. Nếu hai phim có góc Cobb gần bằng nhau, liệu chúng có cùng hình thái cột sống cổ không? Từ câu hỏi này, em nghiên cứu hai việc trên bộ dữ liệu CSXA. Trước hết, em đánh giá độ đồng thuận giữa góc do mô hình học sâu ước lượng và góc tham chiếu. Sau đó, em dùng vị trí các đốt sống để phân loại hình thái.',
    'Trên cùng một phim, em lấy trị tuyệt đối của chênh lệch giữa góc dự đoán và góc tham chiếu. Trung bình các sai số đó là MAE. So với ResNet-18 dùng hàm mất mát MSE, mô hình thác giảm MAE từ 3,075° xuống 2,118°. Số phim có sai số không quá 5° tăng từ 606 lên 699. Đây là ngưỡng em lựa chọn để so sánh hai mô hình trong nghiên cứu này.',
    'Một góc tổng thể gần bằng không có thể xuất hiện cả khi cột sống thẳng và khi hai đoạn cong ngược chiều nhau. Vì thế em đánh giá cả vị trí từng đốt sống. Về ngưỡng đánh giá, Marques báo cáo mức thay đổi tối thiểu có thể phát hiện khi cùng một người đo lặp lại là 5° cho nhiều loại góc Cobb gộp chung và 6,2° riêng cho C2–C7. Đây là hai thông số về phép đo lặp, khác với tiêu chí sai số dự đoán trong đồ án.',
    'Em dùng bộ CSXA do Ran và cộng sự công bố trên Scientific Data năm 2024, DOI 10.1038/s41597-024-03383-0. Mỗi ảnh ghép với một tệp tọa độ và một dòng thông tin. Trong 4.963 tệp có đuôi .png, có 4 ảnh thực chất được mã hóa JPEG. Em tính hướng bờ dưới của C2 và C7 rồi lấy hiệu. Khi so với góc tham chiếu đã làm tròn đến hai chữ số thập phân, chênh lệch tối đa khoảng năm phần nghìn độ.',
    'Bảng Excel có 5.000 dòng sau tiêu đề, trong đó 37 dòng trống. Cả 4.963 mã có dữ liệu đều có ảnh. Hồ sơ P_0799 có góc Cobb nhưng thiếu nhãn bệnh lý nên quy trình hiện tại loại hồ sơ này. Em chia 4.962 ca còn lại theo tỷ lệ xấp xỉ 70, 15 và 15 phần trăm, phân tầng theo hình thái. Hai kiểu cong chữ S trong dữ liệu gốc được gộp thành một lớp.',
    'Em đệm viền để giữ tỷ lệ ảnh rồi tăng tương phản cục bộ. Ở giai đoạn hai, mô hình quay lại ảnh gốc để cắt vùng cổ theo các mốc vừa dự đoán. Các mốc tham chiếu chỉ phục vụ đánh giá trên tập kiểm thử. Trong 26 đặc trưng, nhóm G6 gồm bốn độ lệch có dấu của tâm C3 đến C6 so với đường nối C2 và C7, chỉ số Ishihara và một chỉ số cho biết đường cong đổi phía. Để mô tả các đoạn cong ngược chiều, em giữ cả hướng và độ lớn của góc. Sáu nhóm gồm góc C2–C7 (2 biến), góc C2–C6 (2), độ nghiêng (6), góc liên đốt (5), cung vùng (5) và dây cung (6).',
    'Trước hết em giữ nguyên ResNet-18 để so sánh MSE, L1, Smooth L1 và Wing trên tập thẩm định. Sau khi chọn Smooth L1, em so sánh các kiến trúc. Tổ hợp năm mạng với ba phép biến đổi lúc suy luận đạt MAE 2,595°. Tuy vậy, sai khác giữa dự đoán và tham chiếu vẫn biến đổi theo độ lớn của góc. Em chuyển sang định vị các mốc để xem sai số phát sinh ở đâu. Em thử ResNet-18, ResNet-34, ResNet-50, EfficientNetV2-S và ConvNeXt-Tiny. Trên tập thẩm định, ConvNeXt-Tiny có MAE 2,754° nên em dùng mạng này làm đối chứng đơn trong phép thử nhiễu.',
    'Ở tuần 13, mô hình học vị trí 23 mốc trên lưới 96 × 96. Em tăng trọng số cho các góc ít gặp. Sang tuần 14, hai mạng ZoomFPN dùng lưới 192 × 192 trên vùng phóng đại. Hai cột cuối gần bằng nhau. Đây là lý do em kiểm tra riêng mức cải thiện do bước kết hợp cuối. Tuần 15 tập trung vào phân loại và đánh giá độ bền.',
    'Em lấy sai số tuyệt đối của ResNet-18 trừ sai số của mô hình thác trên từng phim. Với 2.000 lần lấy mẫu lại theo cặp, mức giảm trung bình là 0,957°, khoảng tin cậy 95% từ 0,796° đến 1,116°. Kiểm định Wilcoxon so sánh thứ hạng chênh lệch. Với ngưỡng 5°, McNemar chỉ dùng 131 cặp bất đồng, gồm 112 ca mới đạt và 19 ca mất ngưỡng. So riêng với Dual-ZoomFPN, khoảng tin cậy của mức giảm trải từ âm 0,026° tới dương 0,030°, bao gồm cả số không.',
    'Mỗi điểm bên trái là một phim. Trục tung là dự đoán trừ góc tham chiếu. Độ chệch trung bình gần không nhưng hai điểm ở hai đầu vẫn lệch hơn 20°. Độ rộng giới hạn đồng thuận giảm khoảng 3,92° so với ResNet-18. Cả hai giới hạn vẫn vượt ngưỡng 5° em chọn. Kiểm định xu hướng có p xấp xỉ 0,181 nên em chưa thấy bằng chứng rõ về sai lệch tỷ lệ.',
    'Radimský dùng cùng nguồn CSXA và báo cáo MAE 2,447°. Mức chênh lệch số học là 13,4%, nhưng chưa xác nhận hai mô hình được đánh giá trên cùng các phim. Nakarai dùng trung vị và kiểm thử ngoài cơ sở trên 79 phim. Phân tích gộp của Zhu dùng sai số tuyệt đối trung bình theo góc tròn. Em dùng các kết quả này để đặt đồ án vào bối cảnh nghiên cứu, tránh xếp hạng trực tiếp. Khi bỏ cả hai nhánh phóng đại trong chính mô hình của em, MAE tăng 0,190°. Đây là bằng chứng nội bộ về vai trò của bước phóng đại. Nó chưa tách được nguyên nhân chênh lệch với mô hình của Radimský.',
    'MRE là khoảng cách trung bình từ mốc dự đoán đến mốc tham chiếu. Trên hệ tọa độ 384 × 384, cặp ZoomFPN đạt 1,158 pixel. Khi kết hợp tọa độ của nhiều giai đoạn, MRE là 1,160 pixel. Để xem có thể dùng C2–C6 thay thế hay không, em chọn 374 phim có độ nét tương đối ở C7 dưới trung vị. Trên chính nhóm này, phương pháp C2–C7 sau hiệu chỉnh cho sai số thấp hơn. Độ nét là chỉ báo gián tiếp về khả năng quan sát C7.',
    'Trong 149 phim chữ S, mô hình nhận đúng 85 phim, nhầm 34 phim thành cổ thẳng và 28 phim thành ưỡn cổ. Hai phim còn lại được xếp vào nhóm gù. F1 của lớp chữ S tăng từ 12,15% lên 62,27%. Đối chứng ở đây là hồi quy logistic dùng góc Cobb tham chiếu. Mô hình cuối dùng đặc trưng từ tọa độ và góc dự đoán trên ảnh. Em chọn HGB để học các ngưỡng chia phi tuyến và MLP để kết hợp thông tin từ nhiều vị trí trên đường cong. Sau đó em kiểm tra xem nhóm biến nào thực sự giúp nhận diện chữ S. Em thử thêm SVC với nhân RBF. Trên 743 ca thẩm định, em chia năm phần để tạo dự đoán ngoài từng phần bằng hồi quy logistic, kết hợp xác suất từ các mạng ảnh với thông tin hình học. Hai mức F1 12,15% và 17,82% dùng hai đối chứng khác nhau. Mức thứ hai dùng HGB và MLP với hai biến từ góc dự đoán.',
    'Nhóm gù cổ có sai số lớn nhất. Trong 77 ca, khoảng dự đoán chứa góc tham chiếu ở 70 ca, thấp hơn mục tiêu 95%. Để chọn phim cần bác sĩ đọc lại, em dùng phiên bản đã hiệu chỉnh Passing–Bablok. Em xếp phim theo độ rộng khoảng dự đoán và mô phỏng việc tách một phần tư số phim có khoảng rộng nhất để đọc lại. Kết quả 94,83% chỉ mô tả 561 phim giữ lại. Kiểm định Kruskal–Wallis cho thấy sai số khác nhau giữa bốn hình thái (p = 0,0069). Em chưa thấy khác biệt theo tuổi, giới, triệu chứng và độ rõ C7. Cần thận trọng vì nhóm không triệu chứng chỉ có 23 ca.',
    'Em so sánh mô hình thác với ConvNeXt-Tiny toàn ảnh trong cùng điều kiện. Ngoài ảnh gốc, em mô phỏng xoay, nhiễu Gaussian, thay đổi độ sáng, tương phản, mờ vùng C7 và lệch khung. Thử nghiệm dùng vùng cắt đã lưu. Hai số 2,22° và 2,85° là trung bình qua mười điều kiện. Các mức tăng được tính so với ảnh gốc trong cùng phép thử, với MAE 2,1196° khi không tăng cường lúc suy luận.',
    'Điểm sáng nhất nằm trong vùng đốt sống ở 99,60% số phim, còn tỷ trọng cường độ trong vùng chỉ khoảng một nửa. Một chỉ số cho biết điểm cao nhất ở đâu, chỉ số kia xét toàn bộ bản đồ. Vì vậy em vẫn cần thử nghiệm che từng vùng ảnh nếu muốn xác định mức ảnh hưởng của nền.',
    'Đối với tổ hợp hồi quy tuyến tính, em dùng đầu ra trên 743 ca thẩm định làm mốc tham chiếu cho SHAP. Hai nhánh phóng đại đóng góp lớn nhất. Khi bỏ hai nhánh và tối ưu lại trọng số, MAE tăng 0,190°. Đây là thay đổi hiệu năng khi can thiệp vào cấu hình mô hình. Tỷ lệ SHAP không cho biết phần trăm sai số mà một nhánh làm giảm.',
    'Em dùng hồi quy logistic để xếp hạng SHAP, rồi huấn luyện lại HGB và MLP trên tập huấn luyện cho từng nhóm biến. Hai mô hình này có trọng số 0,225 và 0,775. Khi bỏ G6, độ chính xác giảm từ 82,62% xuống 74,20% và F1 chữ S từ 61,48% xuống 44,26%. Mốc 83,02% ở slide 13 thuộc mô hình xếp chồng cuối. Em giữ nhóm G6 vì khi bỏ nhóm này, cả độ chính xác và F1 chữ S đều giảm. Kết quả tốt hơn sau khi bỏ G5 chỉ là gợi ý để kiểm tra trên dữ liệu mới.',
    'Trên 748 phim nội bộ, mô hình thác giảm MAE gần một độ và có thêm 93 phim đạt ngưỡng. Vẫn còn 49 phim vượt 5°. Em đã dùng kết quả phân tích lỗi nhiều lần để điều chỉnh thiết kế, nên bước tiếp theo là giữ cố định mô hình và đánh giá trên dữ liệu mới tại nhiều cơ sở.',
    'Đây là bài tập lớn cá nhân. Em là Phạm Tuấn Dũng, mã số sinh viên 202414489, thực hiện 100% các phần từ chuẩn bị dữ liệu đến báo cáo.',
    'Em xin cảm ơn quý thầy cô và kính mời hội đồng đặt câu hỏi.\n\nSáu câu hỏi phản biện\n\n1. Mốc JSON có quyết định khung cắt khi kiểm thử không?\nKhông. Giai đoạn 1 dự đoán khung cắt. Em dùng mốc tham chiếu để đánh giá định vị và phân tầng độ rõ C7.\n\n2. Tập kiểm thử có độc lập không?\nBa tập tách biệt theo mã và tên ảnh. Em dùng kết quả kiểm thử để phân tích lỗi nhiều lần nên đây là đánh giá nội bộ mang tính thăm dò.\n\n3. Vì sao giữ mô hình thác?\nMức giảm MAE so với Dual-ZoomFPN chỉ là 0,001° (p = 0,9936). RMSE giảm từ 2,954° xuống 2,919°. Cần cân nhắc chi phí suy luận. Giai đoạn 2 vẫn cần khung cắt từ giai đoạn 1.\n\n4. SHAP và loại biến khác nhau thế nào?\nSHAP phân bổ đóng góp vào dự đoán của mô hình cố định. Thử nghiệm loại biến đo hiệu năng sau khi huấn luyện lại. Mô hình logistic tính SHAP đạt 80,88%, HGB và MLP đủ biến đạt 82,62%, mô hình xếp chồng cuối đạt 83,02%.\n\n5. Độ chệch nhỏ có đủ để thay bác sĩ?\nSai lệch trái dấu có thể triệt tiêu khi tính trung bình. Hai ca P_3833 và P_0562 có sai lệch lần lượt −22,68° và +21,07°. Cần đối chiếu thêm với người đọc độc lập.\n\n6. Bản đồ nhiệt có loại trừ ảnh hưởng của nền không?\nChưa. Điểm cực đại thường nằm tại C2–C7 nhưng vẫn còn cường độ đáng kể ngoài vùng này.',
]

def figures():
    """Use actual predictions for plots and verify metrics before publishing."""
    import pandas as pd
    import numpy as np
    from scipy import stats
    import visualize_week8 as v

    logs = DATA / "logs"
    def table(number):
        return pd.read_csv(next((DATA / "tables").glob(f"table{number}_*.csv")))
    def predictions(name):
        frame = pd.read_csv(logs / f"test_preds_{name}.csv", index_col="patient_id")
        if not frame.index.is_unique:
            raise ValueError(name)
        return frame

    with np.load(logs / "week8_plot_cache.npz") as z:
        cache = dict(z)
    summary = json.loads((logs / "week8_summary.json").read_text(encoding="utf8"))
    d = predictions("week8_final_master")
    r = predictions("resnet18_mse").loc[d.index]
    dual = predictions("week7_cascade_full").loc[d.index]
    y = d.y_true
    a, b = abs(r.y_pred - y), abs(d.y_w8_cascade - y)
    np.testing.assert_allclose(cache["y_true"], y)
    np.testing.assert_allclose(cache["w8_cas"], d.y_w8_cascade, atol=0.00006)
    np.testing.assert_allclose(r.y_true, y)
    ci = np.percentile(np.random.default_rng(42).choice((a-b).values,(2000,len(y))).mean(1),[2.5,97.5])
    prob = stats.wilcoxon(abs(dual.y_w7_stage2_dual - y), b).pvalue
    checks = [len(d), (a<=5).sum(), (b<=5).sum(), (b>20).sum(), (d.curvature_gt==d.curvature_pred_w8).sum(),
              round(a.mean(),3), round(b.mean(),3), round(b.median(),3), round(prob,4), *ci.round(3)]
    if checks != [748,606,699,2,621,3.075,2.118,1.568,0.9936,0.796,1.116]:
        raise ValueError(f"Results changed. Review TEXT and NOTES before publishing: {checks}")
    out = DATA / "figures"
    # Cross-check the source tables used in slides 10–18 before regenerating.
    low_c7 = table("19b").iloc[-1]
    sub = table(24).iloc[1:]
    s = table(21).iloc[-1]
    abl = table(25)
    zoom = table("25b")
    np.testing.assert_allclose(
        [low_c7.iloc[3], low_c7.iloc[6], low_c7.iloc[7], len(sub),
         (sub["ΔMAE vs W4 (°)"] < 0).sum(), s.iloc[1], s.iloc[5], s.iloc[8],
         *abl.iloc[:3,2], *abl.iloc[:2,6], zoom.iloc[6,3], zoom.iloc[6,2],
         *table("25d").iloc[:2,3], table("20b").iloc[5,7]],
        [3.4796,2.2674,92.25,14,14,83.02,96.13,62.27,82.62,74.20,83.29,
         61.48,44.26,2.3082,6.9856,1.9438,1.5783,94.83])
    v.plot_final_bland_altman_and_ced(cache, summary["final_biostats"], out)
    v.plot_morphology_stacking_and_inflection(cache["y_test_idx"],cache["cm_final"],table(21),cache,out)
    v.plot_master_8week_synthesis(table(23), table(24), table("20b"), summary["scorecard"], out)

    # A separate presentation chart keeps the original four-panel research figure intact.
    df = table(22)
    fig, ax = v.plt.subplots(figsize=(10,6.1))
    labels = ["Ảnh gốc","Xoay ±5°","Xoay ±10°","Gaussian σ = 8","Gaussian σ = 15",
              "Gamma 0,70","Gamma 1,40","Giảm tương phản","Mờ vùng C7","Lệch khung cắt"]
    idx = np.arange(len(labels))
    for offset,col,name,color in [(-.18,"Holistic","ConvNeXt-Tiny toàn ảnh","#8795a7"),
                                   (.18,"Cascade","Mô hình thác","#b51d36")]:
        bars = ax.barh(idx+offset, df[col+" MAE (°)"], height=.33, color=color,label=name)
        ax.bar_label(bars,labels=[f"{x:.2f}".replace(".",",") for x in df[col+" MAE (°)"]],padding=4,fontsize=10)
    ax.set_yticks(idx,labels,fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0,3.95)
    ax.set_xlabel("Sai số tuyệt đối trung bình (°)",fontsize=12)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,fontsize=12,frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out/"fig26_slide.png",dpi=190)
    v.plt.close(fig)
    return {10:next(out.glob("fig27_week8*.png")),13:next(out.glob("fig25_week8*.png")),
            14:out/"fig28_slide.png",15:out/"fig26_slide.png"}


def put(body, value):
    """Clone original paragraph and run styles, keeping the theme and native fields."""
    paras = body.findall("{*}p")
    for p in paras:
        body.remove(p)
    for j,line in enumerate(value.splitlines()):
        p = deepcopy(paras[min(j,len(paras)-1)])
        runs = p.findall("{*}r")
        if not runs:
            runs = [ET.Element("{http://schemas.openxmlformats.org/drawingml/2006/main}r")]
        for el in list(p):
            if ET.QName(el).localname != "pPr":
                p.remove(el)
        for k,part in enumerate(line.split("|")):
            run = deepcopy(runs[min(k,len(runs)-1)])
            t = run.find("{*}t")
            if t is None:
                t = ET.SubElement(run,"{http://schemas.openxmlformats.org/drawingml/2006/main}t")
            t.text = part
            p.append(run)
        body.append(p)


def xml(root):
    return ET.tostring(root,encoding="UTF-8",xml_declaration=True,standalone=True)


def insert_contribution(files):
    """Reuse the conclusion layout and keep the closing slide last."""
    for src, dst in [(20,21),(19,20)]:
        for part in ("slide","notesSlide"):
            base = f"ppt/{part}s/"
            for prefix, suffix in [("",".xml"),("_rels/",".xml.rels")]:
                key = base + prefix + part + str(src) + suffix
                data = files[key]
                if prefix:
                    for target in ("slide","notesSlide"):
                        data = data.replace(f"/{target}{src}.xml".encode(),f"/{target}{dst}.xml".encode())
                else:
                    root = ET.fromstring(data)
                    for field in root.findall('.//{*}fld[@type="slidenum"]/{*}t'):
                        field.text = str(dst)
                    data = xml(root)
                files[key.replace(str(src), str(dst))] = data
    path = "ppt/_rels/presentation.xml.rels"
    rels = ET.fromstring(files[path])
    rel = deepcopy(next(r for r in rels if r.get("Target")=="slides/slide20.xml"))
    rel.set("Id","rIdClosing21")
    rel.set("Target","slides/slide21.xml")
    rels.append(rel)
    files[path] = xml(rels)
    path = "ppt/presentation.xml"
    root = ET.fromstring(files[path])
    ids = root.find("{*}sldIdLst")
    last = deepcopy(ids[-1])
    last.set("id",str(max(int(x.get("id")) for x in ids)+1))
    last.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id",rel.get("Id"))
    ids.append(last)
    files[path] = xml(root)
    path = "[Content_Types].xml"
    root = ET.fromstring(files[path])
    for item in list(root):
        name = item.get("PartName","")
        if name in ("/ppt/slides/slide20.xml","/ppt/notesSlides/notesSlide20.xml"):
            new = deepcopy(item)
            new.set("PartName",name.replace("20.xml","21.xml"))
            root.append(new)
    files[path] = xml(root)
    if "docProps/app.xml" in files:
        root = ET.fromstring(files["docProps/app.xml"])
        for key in ("Slides","Notes"):
            for el in root.findall("{*}"+key):
                el.text = "21"
        files["docProps/app.xml"] = xml(root)


def main():
    plots = figures()
    with zipfile.ZipFile(TEMPLATE) as z:
        files = {name:z.read(name) for name in z.namelist()}
    insert_contribution(files)
    if len(NOTES)!=21 or len(TEXT)!=21:
        raise ValueError("Expected 21 slides and notes")
    for i, note in enumerate(NOTES,1):
        path = f"ppt/slides/slide{i}.xml"
        slide = ET.fromstring(files[path])
        shapes = {int(s.find(".//{*}cNvPr").get("id")):s for s in slide.findall(".//{*}sp")}
        for sid, value in TEXT[i].items():
            put(shapes[sid].find("{*}txBody"), value)
        for (row,col),value in CELLS.get(i,{}).items():
            cell = slide.findall(".//{*}tr")[row].findall("{*}tc")[col]
            put(cell.find("{*}txBody"),value)
        if i in plots:
            rels = ET.fromstring(files[f"ppt/slides/_rels/slide{i}.xml.rels"])
            target, = [r.get("Target") for r in rels if r.get("Type").endswith("/image")]
            media = posixpath.normpath(posixpath.join("ppt/slides",target))
            if media not in files:
                raise ValueError(media)
            if media.endswith(".jpg"):
                media = media[:-4] + "_updated.png"
                for rel in rels:
                    if rel.get("Target") == target:
                        rel.set("Target", "../media/" + posixpath.basename(media))
                files[f"ppt/slides/_rels/slide{i}.xml.rels"] = xml(rels)
            files[media] = plots[i].read_bytes()
        if i == 21:
            for run in shapes[2].findall(".//{*}rPr"):
                run.set("sz", "4300")
        files[path] = xml(slide)
        path = f"ppt/notesSlides/notesSlide{i}.xml"
        notes = ET.fromstring(files[path])
        body, = [s.find("{*}txBody") for s in notes.findall(".//{*}sp")
                 if s.find('.//{*}ph[@type="body"]') is not None]
        put(body,note)
        files[path] = xml(notes)
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        for dest in (ALT, OUT):
            draft = Path(tmp)/dest.name
            with zipfile.ZipFile(draft,"w",zipfile.ZIP_DEFLATED) as z:
                for name, data in files.items():
                    z.writestr(name,data)
            with zipfile.ZipFile(draft) as z:
                if z.testzip():
                    raise ValueError("Invalid PowerPoint archive")
            os.replace(draft,dest)
            print("Saved",dest)


if __name__ == "__main__":
    main()



