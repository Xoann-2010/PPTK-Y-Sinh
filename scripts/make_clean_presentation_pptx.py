"""Rebuild the 20-slide HUST deck and notes from its archived layout.
Run python -B scripts/make_clean_presentation_pptx.py from the project root.
Use scripts/audit_csxa_results.py --refit to refresh Doi_chieu_G1_G6.csv.
"""
import csv
import os
import posixpath
import sys
import subprocess
import tempfile
import zipfile
from pathlib import Path
from copy import deepcopy
from lxml import etree as ET

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "reports" / "TongKet"
OUT = DIR / "Bao_cao_thuyet_trinh_CSXA_HUST_gon.pptx"
TEMPLATE = DIR / "backup_thuyet_trinh_20" / "Bao_cao_thuyet_trinh_CSXA_HUST.pptx"
FIG = ROOT / "outputs/figures/fig_minh_hoa_bai_toan.png"
SCRIPT = DIR / "Loi_thuyet_trinh_CSXA_HUST_gon.md"

TEXT = {
  "2": {
    "3": "BÁO CÁO BÀI TẬP LỚN  •  TUẦN 8–15",
    "4": "Phân tích hồi quy học sâu, đánh giá độ đồng thuận\nthống kê trong ước lượng góc Cobb C2–C7 và\nphân loại hình thái cột sống cổ trên bộ dữ liệu CSXA",
    "10": "Phạm Tuấn Dũng   •   202414489\nPhương pháp thống kê dữ liệu y sinh\nGiảng viên hướng dẫn   TS. Trần Anh Vũ"
  },
  "3": {
    "10": "Góc Cobb và bốn hình thái cột sống cổ",
    "12": "Dữ liệu X-quang CSXA",
    "14": "Chọn mẫu và trích xuất đặc trưng",
    "16": "Ước lượng góc và phân loại hình thái",
    "18": "Kết quả và đối chiếu với các nghiên cứu",
    "20": "SHAP và thử nghiệm loại biến",
    "22": "Kết luận và đóng góp cá nhân"
  },
  "4": {
    "2": "Vì sao góc Cobb chưa đủ để mô tả hình thái?",
    "10": "Cách đo góc Cobb\nLấy độ nghiêng bờ dưới C2 trừ độ nghiêng bờ dưới C7. Bóng vai có thể che khuất C7.",
    "13": "Cổ thẳng hay đường cong chữ S?\nHai đoạn cong ngược chiều có thể bù trừ, khiến góc Cobb gần giống với cổ thẳng."
  },
  "5": {
    "2": "Các nghiên cứu trước và hướng tiếp cận của đồ án",
    "8": "Ba bước đo góc và một bước phân loại hình thái",
    "10": "Hồi quy toàn ảnh\nMAE 2,595°",
    "13": "Tổ hợp lai 23 mốc\nMAE 2,310°",
    "16": "Phóng đại vùng cổ\nMAE 2,119°",
    "19": "Phân loại bốn lớp\nĐúng 83,02%"
  },
  "6": {
    "2": "Dữ liệu CSXA gồm 4.963 phim X-quang cổ nghiêng",
    "8": "Bệnh viện Dongzhimen, Bắc Kinh\nRan và cộng sự công bố bộ dữ liệu trên Scientific Data năm 2024.",
    "11": "Bảng Excel\n126 cột gồm tuổi, giới, bệnh lý, góc Cobb và hình thái.\nGộp hai kiểu chữ S thành một lớp.",
    "14": "Ảnh X-quang\nPhim cổ nghiêng, kích thước trung bình 571 × 739 px.\nMô hình nhận ảnh mức xám.",
    "17": "Tọa độ JSON\nMỗi phim có 23 mốc. C2 có ba mốc, mỗi đốt từ C3 đến C7 có bốn mốc.",
    "19": "Đối chiếu trên 4.962 ca đủ nhãn\nGóc tính từ mốc khớp với Excel. Làm tròn trong CSV tạo chênh lệch tối đa 0,005°."
  },
  "7": {
    "2": "Chọn mẫu và phân bố góc Cobb",
    "9": "4.962 ca đủ nhãn\nTrong 5.000 dòng Excel có 37 dòng trống. Loại thêm P_0799 vì thiếu nhãn bệnh lý.",
    "12": "Chia theo bốn hình thái\n3.471 ca huấn luyện, 743 ca thẩm định và 748 ca kiểm thử. Mã hồ sơ không trùng giữa các tập.",
    "15": "Góc trung bình 9,02° ± 12,45°\nCổ thẳng, ưỡn cổ và chữ S có nhiều góc trùng nhau, nhất là từ 0° đến 15°.",
    "17": "Tỷ lệ gù cổ 10,2% và chữ S 19,8% trên 4.962 ca."
  },
  "8": {
    "2": "Từ ảnh X-quang đến 26 đặc trưng hình học",
    "9": "Sáu nhóm đặc trưng từ 23 mốc\nG1–G2 đo góc C2–C7 và C2–C6. G3–G4 đo độ nghiêng và góc liên đốt. G5 mô tả cung vùng. G6 đo độ lệch C3–C6 và sự đổi phía.",
    "12": "Giữ nguyên tỷ lệ ảnh\nThu phóng đồng đều và đệm viền đến 384 × 384 px.",
    "15": "Làm rõ bờ xương\nCLAHE tăng tương phản cục bộ. Ảnh và mốc được xoay cùng nhau.",
    "18": "Tăng trọng số cho góc hiếm\nLàm mượt phân bố nhãn bằng LDS để chú ý hơn đến ca gù hoặc ưỡn nhiều.",
    "21": "Kiểm tra vai trò từng nhóm\nXếp hạng bằng SHAP, sau đó bỏ từng nhóm và huấn luyện lại."
  },
  "9": {
    "2": "Hồi quy toàn ảnh có xu hướng đánh giá thấp độ cong lớn",
    "9": "Vì sao ghép năm mạng?\nCác mạng có thể dự đoán lệch trái dấu. Khi kết hợp, MAE giảm từ 2,686° của ConvNeXt-Tiny xuống 2,595°.",
    "12": "Sai lệch thay đổi theo góc\nĐường xu hướng dốc xuống (p < 0,0001). Với góc lớn, dự đoán thường gần trung bình hơn giá trị tham chiếu.",
    "15": "Giới hạn đồng thuận 95% từ −6,95° đến +6,23°\nEm chuyển sang định vị từng đốt để kiểm tra sai số ở bờ xương."
  },
  "10": {
    "2": "Định vị 23 mốc và phóng đại vùng cổ",
    "9": "Vì sao cắt từ ảnh gốc?\nDải cổ chỉ rộng khoảng 49 px trên ảnh 384 × 384 px. Cắt từ ảnh gốc giúp giữ chi tiết bờ dưới C7.",
    "12": "Định vị trên toàn ảnh\nAnatFPN dự đoán mốc trên lưới 96 × 96. Khi ghép với hồi quy toàn ảnh, MAE còn 2,310°.",
    "15": "Phóng đại theo mốc dự đoán\nDual-ZoomFPN dùng lưới 192 × 192. MAE đạt 2,119°. Khi ghép thêm các nhánh trước, MAE còn 2,118°."
  },
  "11": {
    "2": "Phân loại hình thái và chọn phim cần đọc lại",
    "9": "Vì sao kết hợp ảnh và mốc?\nHGB học các ngưỡng phi tuyến. MLP kết hợp vị trí nhiều đốt để nhận ra chữ S.\nMô hình xếp chồng dùng cả đặc trưng hình học và dự đoán từ ảnh.",
    "12": "Khoảng dự đoán 95%\nCQR-Mondrian hiệu chuẩn theo nhóm hình thái. Khoảng dự đoán chứa góc tham chiếu ở 722/748 phim (96,52%).",
    "15": "Mô phỏng tách 187 phim để đọc lại\nSau hiệu chỉnh, MAE là 2,142° trên 748 phim. Tách 25% có khoảng rộng nhất, 561 phim còn lại đạt MAE 1,980° và 94,83% trong ngưỡng 5°."
  },
  "12": {
    "2": "Sai số đo góc trên 748 phim kiểm thử",
    "9": "2,118°\nMAE mô hình cuối",
    "12": "93,45%\n699 phim sai số ≤ 5°",
    "15": "0,9712\nĐộ đồng thuận ICC(2,1)",
    "18": "0,902 px\nSai số mốc trung vị (Dual-ZoomFPN)",
    "21": "So với ResNet-18, MAE giảm 31,1% và có thêm 93 phim đạt ngưỡng 5°.\nSo với Dual-ZoomFPN, MAE chỉ giảm 0,001° (Wilcoxon p = 0,9936)."
  },
  "13": {
    "2": "Góc dự đoán và góc tham chiếu đồng thuận đến đâu?",
    "10": "Bland–Altman\nĐộ chệch −0,119°. Giới hạn 95% từ −5,84° đến +5,60°, vượt ngưỡng ±5°.",
    "13": "Passing–Bablok\nHệ số góc 0,994. KTC 95% từ 0,978 đến 1,010 chưa đủ chứng minh tương đương.",
    "16": "Khi C7 khó quan sát\nTrên 374 phim, MAE là 3,48° khi thay C7 bằng C6 và 2,27° khi giữ C7 sau hiệu chỉnh."
  },
  "14": {
    "2": "Phân loại đúng 621 trong 748 phim kiểm thử",
    "7": "F1 chữ S tăng từ 12,15% lên 62,27%",
    "11": "AUC vĩ mô 96,13%\nTrong 149 phim chữ S, mô hình nhận đúng 85 phim và nhầm 34 phim với cổ thẳng.",
    "12": "Ảnh gốc và chín biến đổi mô phỏng",
    "15": "Nhiễu Gaussian mạnh làm MAE tăng nhiều nhất, thêm 0,643°."
  },
  "15": {
    "2": "Đối chiếu với các nghiên cứu đã công bố"
  },
  "16": {
    "2": "SHAP cho thấy vai trò của vùng cổ và các đốt giữa",
    "10": "Hai nhánh phóng đại chiếm 72,6%\nĐây là tỷ trọng SHAP tuyệt đối trung bình. Khi bỏ cả hai nhánh, MAE tăng từ 2,118° lên 2,308°.",
    "13": "Năm biến đứng đầu đều thuộc G6\nVới hồi quy logistic, độ lệch C5 có SHAP tuyệt đối trung bình cao nhất. Riêng lớp chữ S, C4 đứng đầu."
  },
  "17": {
    "2": "Chỉ giữ 8 biến, độ chính xác đạt 83,29%",
    "7": "Huấn luyện lại HGB và MLP trên 3.471 ca. So sánh độ chính xác với mốc 26 biến trên 748 phim.",
    "10": "Giữ hai biến góc C2–C7 và sáu biến dây cung, số phim đúng tăng từ 618 lên 623.\nF1 chữ S tăng từ 61,48% lên 63,80%. Cần kiểm tra lại trên dữ liệu mới."
  },
  "18": {
    "2": "Kết quả chính và giới hạn nghiên cứu",
    "9": "Kết quả trên 748 phim\nMAE giảm 31,1% so với ResNet-18. Có 699 phim đạt ngưỡng sai số 5°.\nMô hình xếp chồng phân loại đúng 621 phim (83,02%).\nTrong thử nghiệm riêng, HGB và MLP với 8 biến nhận đúng 623 phim (83,29%).",
    "12": "Giới hạn cần kiểm tra\n49 phim có sai số trên 5°, trong đó hai phim lệch hơn 20°.\nĐộ phủ ở nhóm gù cổ là 90,91%, thấp hơn mục tiêu 95%.\nCần cố định mô hình và kiểm thử trên phim mới từ cơ sở khác."
  },
  "19": {
    "2": "Đóng góp cá nhân",
    "8": "Bài tập lớn cá nhân  •  Tuần 8–15",
    "12": "Kết quả bàn giao\nBộ dữ liệu đã đối chiếu, mã huấn luyện và kiểm định, bảng kết quả, báo cáo Word và bài thuyết trình."
  }
}

TABLES = {
  "5": [
    [
      "Nghiên cứu",
      "Kết quả chính",
      "Vấn đề đồ án cần kiểm tra"
    ],
    [
      "Ran (2024)",
      "4.963 phim với 23 mốc giải phẫu mỗi phim",
      "Có thể dùng cùng 23 mốc để đo góc và phân loại bốn hình thái?"
    ],
    [
      "Marques (2020)\nFujimori (2022)",
      "Marques đánh giá độ lặp lại. CNN của Fujimori dùng bốn mốc, MAE 3,3°.",
      "MAE không cho biết sai lệch trên từng phim. Giới hạn đồng thuận rộng đến đâu?"
    ],
    [
      "Zhu (2025)",
      "CMAE gộp từ 17 nghiên cứu là 2,99°.",
      "Kết quả gộp chưa cho biết sai số riêng ở từng hình thái cổ."
    ],
    [
      "Radimský (2026)\nKannan (2025)",
      "U-Net đo góc với MAE 2,447°. CervNet phân loại thoái hóa.",
      "Góc tổng thể có thể bỏ sót chữ S. Vị trí C3–C6 có giúp phân biệt với cổ thẳng?"
    ]
  ],
  "12": [
    [
      "Mô hình",
      "MAE (°)",
      "MedAE (°)",
      "≤ 5°",
      "ICC(2,1)",
      "p xu hướng"
    ],
    [
      "ResNet-18 với MSE",
      "3,075",
      "2,538",
      "81,02%",
      "0,9472",
      "0,0229"
    ],
    [
      "Tổ hợp năm mạng toàn ảnh",
      "2,595",
      "2,075",
      "87,97%",
      "0,9597",
      "< 0,0001"
    ],
    [
      "Tổ hợp toàn ảnh và mốc",
      "2,310",
      "1,829",
      "90,78%",
      "0,9682",
      "0,1975"
    ],
    [
      "Dual-ZoomFPN",
      "2,119",
      "1,594",
      "93,18%",
      "0,9707",
      "0,5646"
    ],
    [
      "Mô hình thác cuối",
      "2,118",
      "1,568",
      "93,45%",
      "0,9712",
      "0,1809"
    ]
  ],
  "14": [
    [
      "Phương pháp",
      "Chính xác",
      "F1 vĩ mô",
      "F1 chữ S"
    ],
    [
      "Logistic, góc tham chiếu",
      "65,11%",
      "54,23%",
      "12,15%"
    ],
    [
      "12 biến hình học",
      "77,81%",
      "74,59%",
      "43,15%"
    ],
    [
      "26 biến hình học",
      "82,62%",
      "81,03%",
      "61,48%"
    ],
    [
      "Mô hình xếp chồng",
      "83,02%",
      "81,58%",
      "62,27%"
    ]
  ],
  "15": [
    [
      "Nghiên cứu",
      "Dữ liệu",
      "Bài báo",
      "Đồ án",
      "Cách diễn giải"
    ],
    [
      "Radimský (2026)",
      "Atlas, 4.963 phim",
      "MAE\n2,447°",
      "MAE\n2,118°",
      "MAE thấp hơn 0,329° (13,4%). Phóng đại có thể giúp thấy rõ C7, nhưng chưa xác nhận cùng tập kiểm thử."
    ],
    [
      "Fujimori (2022)",
      "4.546 phim của 1.674 người",
      "MAE\n3,3°",
      "MAE\n2,118°",
      "MAE thấp hơn 1,182°. Nguồn phim khác nhau và Fujimori dùng kiểm định chéo 5 phần."
    ],
    [
      "Zhu (2025)",
      "17 nghiên cứu đo góc Cobb",
      "CMAE\n2,99°",
      "MAE\n2,118°",
      "CMAE xét tính tuần hoàn của góc. Các nghiên cứu không chỉ xét C2–C7."
    ],
    [
      "Nakarai (2025)",
      "79 phim kiểm định ngoài",
      "MedAE\n2,46°",
      "MedAE\n1,568°",
      "Trung vị thấp hơn 0,892°. Đồ án mới kiểm thử nội bộ, còn Nakarai kiểm định ngoài."
    ],
    [
      "Kannan (2025)",
      "CSXA và F1000",
      "Chính xác\n99,09%",
      "Chính xác\n83,02%",
      "CervNet nhận diện thoái hóa. Đồ án phân loại bốn hình thái."
    ]
  ],
  "17": [
    [
      "Đặc trưng",
      "Số biến",
      "Chính xác",
      "Δ\n(điểm %)",
      "F1 chữ S",
      "Diễn giải"
    ],
    [
      "Đủ sáu nhóm",
      "26",
      "82,62%",
      "0,00",
      "61,48%",
      "Mốc so sánh"
    ],
    [
      "Bỏ G6",
      "20",
      "74,20%",
      "−8,42",
      "44,26%",
      "Bỏ thông tin dây cung"
    ],
    [
      "Chỉ giữ G1",
      "2",
      "66,58%",
      "−16,04",
      "17,82%",
      "Hai góc C2–C7 dự đoán"
    ],
    [
      "Bỏ G2",
      "24",
      "83,02%",
      "+0,40",
      "63,12%",
      "Bỏ hai biến C2–C6"
    ],
    [
      "Bỏ G5",
      "21",
      "83,29%",
      "+0,67",
      "63,00%",
      "Bỏ thông tin cung vùng"
    ],
    [
      "Chỉ giữ G1 + G6",
      "8",
      "83,29%",
      "+0,67",
      "63,80%",
      "623/748 phim đúng"
    ]
  ],
  "19": [
    [
      "STT",
      "Họ và tên",
      "MSSV",
      "Công việc thực hiện trong tám tuần",
      "Đóng góp"
    ],
    [
      "01",
      "Phạm Tuấn Dũng",
      "202414489",
      "Chuẩn bị dữ liệu, huấn luyện mô hình, kiểm định thống kê, phân tích SHAP và viết báo cáo.",
      "100%"
    ]
  ]
}

NOTES = [
  "Em kính chào thầy và các bạn. Em là Phạm Tuấn Dũng. Hôm nay em xin trình bày kết quả bài tập lớn trong tám tuần, từ tuần 8 đến tuần 15.",
  "Đề tài xuất phát từ một câu hỏi. Nếu hai phim có góc Cobb gần nhau thì hình thái cột sống cổ có giống nhau không? Em dùng CSXA để ước lượng góc C2–C7, kiểm tra độ đồng thuận với nhãn tham chiếu và phân loại bốn hình thái.",
  "Trước hết, em sẽ minh họa vì sao một góc chưa đủ để mô tả hình dạng đường cong. Sau đó, em trình bày cách chia dữ liệu và lý do chuyển từ hồi quy toàn ảnh sang định vị mốc. Phần cuối tập trung vào sai số trên từng phim và kết quả khi chỉ giữ tám biến.",
  "Ở hình trái, em tính góc Cobb bằng cách lấy độ nghiêng bờ dưới C2 trừ độ nghiêng bờ dưới C7. Bóng vai có thể che bờ dưới C7. Trong nghiên cứu của Zhang năm 2019, chỉ 29 trên 57 phim nhìn rõ hoàn toàn bờ này. Tỷ lệ đó thuộc mẫu của Zhang. Ở hình phải, đường đứt nét nối C2 và C7. Với phim chữ S, các đốt ở giữa nằm về hai phía của đường nối. Đây là thông tin góc tổng thể có thể bỏ sót. Em chọn ngưỡng sai số 5° để so sánh các mô hình trong đồ án. Theo Marques, mức thay đổi tối thiểu có thể phát hiện là 5° khi gộp nhiều góc Cobb và 6,2° riêng cho C2–C7. Đó là chỉ số đo lặp, không phải ngưỡng chấp nhận dự đoán.",
  "Ran cung cấp 23 mốc cho mỗi phim. Marques đánh giá độ lặp lại khi đo, còn Fujimori dùng CNN với bốn mốc và đạt MAE 3,3°. Chỉ nhìn vào sai số trung bình, em chưa biết từng phim lệch bao nhiêu hoặc liệu góc Cobb có phân biệt được cổ thẳng với chữ S hay không. Em kiểm tra độ đồng thuận và dùng thêm vị trí các đốt C3 đến C6. Với bài toán đo góc, em so sánh ba bước trên cùng 748 phim. MAE giảm từ 2,595° xuống 2,310° rồi 2,119°. Phần tiếp theo là phân loại bốn hình thái.",
  "Em dùng bộ CSXA do Ran và cộng sự công bố năm 2024 trên Scientific Data. Ảnh được thu thập tại Bệnh viện Dongzhimen, Bắc Kinh. Mỗi phim ghép với một dòng trong bảng 126 cột và một tệp JSON chứa 23 mốc. Kích thước ảnh trung bình là 571 × 739 pixel. Em tra mốc theo tên vì thứ tự trong JSON có thể khác nhau. Trên 4.962 ca đủ nhãn, góc tính từ hai bờ dưới C2 và C7 khớp với Excel đến sai số máy. CSV đã làm tròn nên chênh tối đa 0,005°.",
  "Trong 5.000 dòng sau tiêu đề có 37 dòng trống. Em loại một hồ sơ thiếu nhãn bệnh lý, còn 4.962 ca. Tuổi trung bình là 39,4 và nữ chiếm 64,5%. Gù cổ chỉ chiếm 10,2%, chữ S chiếm 19,8%. Vì vậy em phân tầng theo hình thái để chia 3.471 ca huấn luyện, 743 ca thẩm định và 748 ca kiểm thử. Các tập không trùng mã hồ sơ hay tên ảnh. Góc Cobb trung bình là 9,02°, độ lệch chuẩn 12,45°. Biểu đồ cho thấy ba nhóm chồng lấn rõ trong khoảng 0° đến 15°.",
  "Em giữ tỷ lệ ảnh khi thu phóng để tránh làm biến dạng góc. CLAHE làm rõ tương phản cục bộ. Khi huấn luyện ở tuần 14, em xoay ảnh và tọa độ trong khoảng ±6°. Phép xoay ±10° dành cho kiểm tra độ bền. LDS giúp tăng trọng số cho các góc ít gặp. G1 và G2 mỗi nhóm gồm một góc dự đoán trực tiếp và một góc tính từ mốc. G6 gồm bốn độ lệch có dấu từ C3 đến C6, chỉ số Ishihara và chỉ số giao cắt. Các biến này cho biết đường cong đổi phía ở đâu. Sáu nhóm G1 đến G6 lần lượt có 2, 2, 6, 5, 5 và 6 biến. G3 đo độ nghiêng đã trừ trung bình, G4 đo góc liên đốt và G5 mô tả cung vùng cùng hướng cong đối nhau.",
  "Em chọn ResNet-18 làm mốc vì mạng gọn và có thể dự đoán góc từ toàn ảnh. Trên cùng mạng này, Smooth L1 có MAE thẩm định thấp nhất trong bốn hàm mất mát, đạt 2,887°. Em thử ResNet-18, ResNet-34, ResNet-50, EfficientNetV2-S và ConvNeXt-Tiny. Trên tập kiểm thử, ConvNeXt-Tiny đạt 2,686°. Kết hợp năm mạng giúp bù sai lệch trái dấu, đưa MAE xuống 2,595°. Tuy nhiên, đường xu hướng dốc xuống với p nhỏ hơn 0,0001. Giới hạn đồng thuận từ −6,95° đến +6,23°. Em chuyển sang định vị mốc để tìm nguyên nhân sai số ở từng đốt.",
  "Trên ảnh 384 × 384 pixel, dải cổ chỉ rộng khoảng 49 pixel. Em dùng AnatFPN để khai thác thông tin ở nhiều tỷ lệ và DSNT để chuyển bản đồ nhiệt 96 × 96 thành tọa độ. Khi ghép với dự đoán toàn ảnh, MAE đạt 2,310°. Em dùng chính mốc dự đoán để cắt vùng cổ từ ảnh gốc. Hai mạng ZoomFPN dùng ResNet-34 và ConvNeXt-Tiny với lưới 192 × 192, cho MAE 2,119°. Tổ hợp thác cuối ghép hai đầu ra này với hai nhánh định vị ban đầu và tổ hợp toàn ảnh. MAE còn 2,118°.",
  "Để nhận ra chữ S, em cần biết các đốt giữa nằm ở phía nào của đường nối C2 và C7. Em dùng cây tăng cường HGB để tìm ngưỡng phi tuyến và mạng MLP để kết hợp vị trí nhiều đốt. Em cũng thử SVC với nhân RBF. Mô hình xếp chồng kết hợp các dự đoán này với hai mạng ảnh và hồi quy logistic, dùng năm phần trên tập thẩm định. Với bài toán đo góc, CQR-Mondrian hiệu chuẩn theo nhóm hình thái dự đoán. Khoảng dự đoán chứa góc tham chiếu ở 722 trên 748 phim, tức 96,52%. Sau hiệu chỉnh, MAE là 2,142°. Nếu tách 187 phim có khoảng rộng nhất, trên 561 phim giữ lại MAE là 1,980° và 94,83% đạt ngưỡng 5°. Đây là mô phỏng, chưa có kết quả bác sĩ đọc lại.",
  "Em so sánh theo cặp trên cùng 748 phim. MAE là trung bình sai số tuyệt đối, MedAE là trung vị. Từ ResNet-18 đến mô hình thác, MAE giảm từ 3,075° xuống 2,118°, tức 31,1%. Khoảng tin cậy 95% của mức giảm 0,957° là từ 0,796° đến 1,116°. Số phim đạt ngưỡng tăng từ 606 lên 699, tức thêm 93 phim. ICC đạt 0,9712. Riêng với Dual-ZoomFPN, trung vị sai số định vị là 0,902 pixel. Tổ hợp cuối chỉ giảm thêm 0,001° so với Dual-ZoomFPN, với p Wilcoxon bằng 0,9936. Cột p trên bảng kiểm tra xu hướng sai lệch theo độ lớn góc.",
  "Mô hình thác có độ chệch trung bình −0,119°, nhưng giới hạn đồng thuận 95% từ −5,84° đến +5,60° vẫn vượt ±5°. Kiểm định xu hướng cho p bằng 0,1809. Hệ số góc Passing–Bablok bằng 0,994, với khoảng tin cậy từ 0,978 đến 1,010. Khoảng này chứa 1 nhưng chưa đủ để khẳng định hai cách đo tương đương. Trên 374 phim có độ rõ C7 dưới trung vị, thay C7 bằng C6 cho MAE 3,48°, cao hơn 2,27° của C2–C7 sau hiệu chỉnh.",
  "Hồi quy logistic dùng một góc Cobb tham chiếu cho F1 chữ S là 12,15%. Khi kết hợp ảnh và các đặc trưng hình học, mô hình xếp chồng đạt 62,27% ở lớp chữ S, độ chính xác chung 83,02% và AUC vĩ mô 96,13%. Trong 621 phim đúng có 85 phim chữ S. Trong 64 phim chữ S bị nhầm, 34 phim được xếp vào cổ thẳng, 28 vào ưỡn và 2 vào gù. Biểu đồ bên phải so sánh ảnh gốc và chín biến đổi mô phỏng. MAE trung bình là 2,22° với mô hình thác và 2,85° với ConvNeXt-Tiny. Nhiễu Gaussian mạnh làm MAE của mô hình thác tăng nhiều nhất, thêm 0,643° so với ảnh gốc.",
  "Radimský báo cáo MAE 2,447°. Kết quả 2,118° của em thấp hơn 0,329°, tức 13,4%. Khi em bỏ hai nhánh phóng đại, MAE tăng 0,190°. Điều đó gợi ý việc phóng đại có ích trong mô hình của em. Chưa thể quy chênh lệch giữa hai nghiên cứu cho riêng bước này vì chưa xác nhận cùng tập phim. MAE thấp hơn Fujimori 1,182°, nhưng Fujimori dùng kiểm định chéo năm phần. Zhu gộp sai số theo góc tròn. Trung vị của em thấp hơn Nakarai 0,892°, nhưng Nakarai đã kiểm tra ngoài cơ sở. Kannan đạt 99,09% khi phân loại có hay không có thoái hóa. Tỷ lệ đó không so trực tiếp được với 83,02% cho bốn hình thái.",
  "Hai nhánh phóng đại chiếm 72,6% tổng giá trị SHAP tuyệt đối trung bình. Đây là tỷ trọng đóng góp vào dự đoán. Khi bỏ hai nhánh và tối ưu lại trọng số, MAE tăng từ 2,118° lên 2,308°. Với phân loại hình thái, em dùng hồi quy logistic để xếp hạng biến. Năm biến đứng đầu đều thuộc G6. Độ lệch C5 đứng đầu khi xét chung, còn C4 đứng đầu riêng cho chữ S. SHAP mô tả mô hình đã học, nên em kiểm tra thêm bằng cách bỏ biến và huấn luyện lại.",
  "Em huấn luyện lại HGB và MLP trên 3.471 ca với cùng cách tăng cường dữ liệu. Trong 748 phim kiểm thử, bộ 26 biến nhận đúng 618 phim, đạt 82,62%. Khi bỏ G6, F1 chữ S giảm từ 61,48% xuống 44,26%. Chỉ dùng G1, F1 còn 17,82%. Khác với hồi quy logistic ở slide 14, G1 dùng hai góc dự đoán, một từ mạng và một tính từ mốc. Khi giữ G1 và G6, chỉ còn tám biến mà mô hình nhận đúng 623 phim, đạt 83,29% và F1 chữ S 63,80%. Bỏ riêng G5 cũng đạt 83,29% nhưng F1 chữ S là 63,00%. Cần kiểm tra lại trên dữ liệu mới.",
  "So với ResNet-18, MAE giảm 31,1%. Trong 748 phim, 699 phim đạt ngưỡng 5° và 49 phim vượt ngưỡng. Hai ca P_0562 và P_3833 lệch lần lượt 21,07° và 22,68°. Nhóm gù có độ phủ 90,91%, thấp hơn mục tiêu 95%. Với phân loại, mô hình xếp chồng đạt 83,02%. Kết quả 83,29% thuộc thử nghiệm riêng của HGB và MLP dùng tám biến. Em đã xem kết quả trên tập kiểm thử nhiều lần. Để biết mô hình có áp dụng được ở cơ sở khác hay không, em cần cố định cấu hình rồi đánh giá trên những phim chưa từng sử dụng.",
  "Đây là bài tập lớn cá nhân. Em là Phạm Tuấn Dũng, mã số sinh viên 202414489, thực hiện 100% công việc từ xử lý dữ liệu, huấn luyện mô hình và kiểm tra kết quả đến viết báo cáo.",
  "Em xin cảm ơn thầy và các bạn đã lắng nghe. Em xin nhận góp ý để hoàn thiện báo cáo.\n\nCÂU HỎI DỰ PHÒNG\n\n1. Khi kiểm thử, khung cắt có lấy từ tệp JSON không?\nMô hình định vị trên toàn ảnh trước rồi dùng mốc dự đoán để xác định khung cắt. Em dùng mốc tham chiếu để đánh giá độ chính xác và phân tích lỗi.\n\n2. Vì sao có hai mức F1 chữ S khi chỉ xét góc Cobb?\nMức 12,15% thuộc hồi quy logistic với một góc tham chiếu. Mức 17,82% thuộc HGB và MLP với hai biến G1, gồm góc dự đoán và góc tính từ mốc dự đoán.\n\n3. Bỏ G5 có chứng minh nhóm này gây nhiễu không?\nChưa. G5 gồm năm biến về cung vùng và hướng cong. Khi bỏ G5, còn 21 biến và độ chính xác tăng 0,67 điểm phần trăm. Cấu hình tám biến G1 + G6 cũng đạt 83,29%, nhưng có F1 chữ S 63,80% so với 63,00% khi bỏ G5. Cần đánh giá lại trên tập mới.\n\n4. Vì sao không chỉ hiệu chỉnh tuyến tính dự đoán toàn ảnh?\nTrong phép thử riêng ở tuần 12, MAE của tổ hợp có trọng số là 2,5966° trước hiệu chỉnh và 2,5977° sau hồi quy bình phương tối thiểu. Hiệu chỉnh toàn cục không giải quyết được việc xác định sai bờ xương trên từng phim.\n\n5. Tổ hợp cuối có tốt hơn Dual-ZoomFPN không?\nChênh lệch MAE là 0,001°, KTC 95% từ −0,026° đến 0,030°, Wilcoxon p = 0,9936. Chưa thấy lợi ích rõ về MAE. Dù chỉ dùng đầu ra ZoomFPN để tính góc, vẫn cần giai đoạn đầu để cắt ảnh.\n\n6. Hệ số góc 0,994 có đủ chứng minh hai cách đo tương đương không?\nChưa đủ. KTC 95% từ 0,978 đến 1,010 chứa 1. Hai giới hạn đồng thuận vẫn vượt ±5°. Cần quy định trước ngưỡng tương đương và đánh giá trên dữ liệu độc lập."
]


BOXES = {"2":{"3":[50,184,790,46,18,17],"4":[50,234,938,223,25,25],"10":[52,478,820,126,18,16]},"3":{"10":[555,139,680,50,19,19],"12":[555,205.3,680,50,19,19],"14":[555,271.6,680,50,19,19],"16":[555,337.9,680,50,19,19],"18":[555,404.2,680,50,19,19],"20":[555,470.5,680,50,19,19],"22":[555,536.8,680,50,19,19]},"4":{"10":[50,512,550,115,19,16],"13":[652,512,578,115,19,16]},"5":{"8":[50,474,1180,54,19,16],"10":[50,544,295,86,16,16],"13":[350,544,295,86,16,16],"16":[650,544,295,86,16,16],"19":[950,544,295,86,16,16]},"6":{"8":[50,119,1180,80,19,17],"11":[50,258,365,223,23,17],"14":[450,258,362,223,23,17],"17":[850,258,372,223,23,17],"19":[50,507,1180,116,18,16]},"7":{"9":[50,122,440,156,21,16],"12":[50,282,440,168,20,16],"15":[50,449,440,163,20,16],"17":[527,574,701,54,14,14]},"8":{"9":[50,459,594,150,18,16],"12":[694,115,526,117,18,16],"15":[694,245,526,117,18,16],"18":[694,375,526,117,18,16],"21":[694,505,526,117,18,16]},"9":{"9":[50,130,425,222,22,17],"12":[50,374,425,235,21,17],"15":[524,505,690,116,17,16]},"10":{"9":[50,519,672,111,18,16],"12":[782,135,450,211,19,17],"15":[782,371,450,242,19,17]},"11":{"9":[50,118,458,253,19,16],"12":[50,395,458,223,19,16],"15":[560,432,662,196,19,16]},"12":{"9":[50,103,275,110,31,15],"12":[350,103,270,110,31,15],"15":[645,103,278,110,31,15],"18":[945,103,292,110,31,15],"21":[50,530,1180,100,17,16]},"13":{"10":[50,485,361,141,18,15],"13":[448,485,370,141,18,15],"16":[848,485,382,141,18,15]},"14":{"7":[47,129,560,58,19,16],"11":[48,451,552,158,18,16],"12":[657,129,588,60,19,16],"15":[658,544,571,85,15,15]},"15":{},"16":{"10":[50,476,555,151,19,16],"13":[655,476,565,151,19,16]},"17":{"7":[47,100,1180,50,16,15],"10":[48,525,1184,105,18,16]},"18":{"9":[55,135,546,470,24,19],"12":[664,135,550,470,24,19]},"19":{"8":[48,111,1195,61,21,16],"12":[48,467,1180,138,19,17]}}

IMAGES = {"7":{"16":[507,121,725,435]},"8":{"7":[43,105,615,330]},"9":{"13":[492,144,746,314]},"10":{"7":[43,98,682,411]},"11":{"13":[528,128,712,259]},"14":{"13":[642,176,589,358]}}

TABLE_LAYOUT = {"5":[108,[54,71,71,71,71],14],"12":[224,[48,48,48,48,48,48],14],"14":[198,[45,45,45,45,45],13],"15":[113,[58,87,87,87,87,87],14],"17":[161,[47,49,49,49,49,49,49],14],"19":[205,[65,157],16]}


A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

def move(shape, coords):
    tr = shape.find('.//{*}xfrm')
    for tag,keys,values in [('off',('x','y'),coords[:2]),('ext',('cx','cy'),coords[2:4])]:
        node=tr.find('{*}'+tag)
        for key,v in zip(keys,values):
            node.set(key,str(round(v*9525)))

def font(run,size,bold,color):
    props=run.find('{*}rPr')
    if props is None:
        props=ET.Element(A+'rPr')
        run.insert(0,props)
    props.clear()
    props.attrib.update({'sz':str(round(size*100)), 'b':'1' if bold else '0','lang':'vi-VN'})
    ET.SubElement(ET.SubElement(props,A+'solidFill'),A+'srgbClr',val=color)
    ET.SubElement(props,A+'latin',typeface='Segoe UI')

def compact(slide,i,shapes):
    k=str(i)
    if 4<=i<=19:
        for sid,shape in shapes.items():
            if sid not in TEXT[k] and sid!='6':
                shape.getparent().remove(shape)
        title=shapes['2'].find('{*}txBody')
        for r in title.findall('.//{*}r'):
            font(r,22,True,'FFFFFF')
    for sid,box in BOXES.get(k,{}).items():
        shape=shapes[sid]
        move(shape,box)
        body=shape.find('{*}txBody')
        bp=body.find('{*}bodyPr')
        bp.attrib.update({'anchor':'t','wrap':'square','lIns':'0','tIns':'0','bIns':'0','rIns':'0'})
        for j,p in enumerate(body.findall('{*}p')):
            pr=p.find('{*}pPr')
            if pr is not None:p.remove(pr)
            pr=ET.Element(A+'pPr',algn='l')
            p.insert(0,pr)
            ET.SubElement(ET.SubElement(pr,A+'lnSpc'),A+'spcPct',val='106000')
            ET.SubElement(ET.SubElement(pr,A+'spcAft'),A+'spcPts',val=str(1750 if i==18 else (0 if i==2 and sid=='4' else 520)))
            accent=(i==2 and sid=='4') or (j==0 and i!=3 and not(i==2 and sid=='10') and not(i==14 and sid=='15'))
            for r in p.findall('{*}r'):
                font(r,box[4 if j==0 else 5],accent or (j==0 and i==2),'B61932' if accent else '232A35')
    for pic in slide.findall('.//{*}pic'):
        sid=pic.find('.//{*}cNvPr').get('id')
        if i==14 and sid=='8':pic.getparent().remove(pic)
        elif sid in IMAGES.get(k,{}):move(pic,IMAGES[k][sid])
    if k in TABLE_LAYOUT:
        y,heights,size=TABLE_LAYOUT[k]
        tab=slide.find('.//{*}graphicFrame')
        move(tab,[44,y,576 if i==14 else 1193,sum(heights)])
        for j,(row,h) in enumerate(zip(tab.findall('.//{*}tr'),heights,strict=True)):
            row.set('h',str(int(h*9525)))
            for c,cell in enumerate(row.findall('{*}tc')):
                focus=(i,j) in [(12,5),(14,4),(17,6)]
                fill='B71932' if not j else ('FCEBED' if focus else ('F3F5F7' if j%2==0 else 'FFFFFF'))
                color='FFFFFF' if not j else ('AE152B' if focus or (i==19 and c==4) else '232A35')
                prop=cell.find('{*}tcPr')
                prop.find('{*}solidFill').find('{*}srgbClr').set('val',fill)
                for run in cell.findall('.//{*}r'):
                    font(run,23 if i==19 and j and c==4 else size,not j or c==0 or focus or (i==19 and c==4),color)


def verify_results():
    with (DIR / 'Doi_chieu_G1_G6.csv').open(encoding='utf-8-sig') as f:
        rows = {r['model']: r for r in csv.DictReader(f)}
    def percent(v):
        return f'{float(v):.2f}%'.replace('.', ',')
    for idx,key in [(1,'Full'),(2,'Drop G6'),(5,'Drop G5'),(6,'G1+G6')]:
        row = TABLES['17'][idx]
        values = rows[key]
        delta=float(values['acc'])-float(rows['Full']['acc'])
        change=(f'{delta:+.2f}' if delta else '0.00').replace('.',',').replace('-','−')
        actual=[percent(values['acc']),change,percent(values['f1_s'])]
        if row[2:5] != actual:
            raise ValueError(f"Refresh slide 17 and speaker notes for {key}")
        row[2:5]=actual
    with (ROOT/'outputs/logs/test_preds_week8_final_master.csv').open(encoding='utf-8-sig') as f:
        data = list(csv.DictReader(f))
    err = [abs(float(r['y_w8_cascade'])-float(r['y_true'])) for r in data]
    if (len(data),sum(x<=5 for x in err),sum(r['curvature_gt']==r['curvature_pred_w8'] for r in data),
            round(sum(err)/len(err),3)) != (748,699,621,2.118):
        raise ValueError('Recheck regression and classification results before publishing')

def xml(node):
    return ET.tostring(node,encoding='UTF-8',xml_declaration=True,standalone=True)

def links(files,path):
    directory, filename=posixpath.split(path)
    rels=ET.fromstring(files[directory+'/_rels/'+filename+'.rels'])
    return {r.get('Id'):posixpath.normpath(posixpath.join(directory,r.get('Target'))).lstrip('/') for r in rels}

def write_text(body,value,kind='shape',boost=0):
    old=body.findall('{*}p')
    for p in old:
        body.remove(p)
    for j,line in enumerate(value.split('\n')):
        p=deepcopy(old[min(j,len(old)-1)])
        runs=p.findall('{*}r')
        for el in list(p):
            if ET.QName(el).localname!='pPr':
                p.remove(el)
        for k,part in enumerate(line.split('|')):
            run=deepcopy(runs[min(k,len(runs)-1)] if runs else ET.Element('{http://schemas.openxmlformats.org/drawingml/2006/main}r'))
            props=run.find('{*}rPr')
            if props is not None:
                if kind=='shape' and ('|' in line or (j>0 and len(old)>1 and len(runs)>1)):
                    props.set('b','1' if k==0 and '|' in line else '0')
                    if '|' not in line and len(runs)>1:
                        # Keep the original body color, not the bullet color.
                        dark=next((x.find('{*}rPr') for x in runs if x.find('{*}rPr') is not None and x.find('{*}rPr').get('b')=='0'),None)
                        if dark is not None:
                            run.replace(props,deepcopy(dark))
                            props=run.find('{*}rPr')
                if boost and props.get('sz'):
                    props.set('sz',str(int(props.get('sz'))+boost))
            t=run.find('{*}t')
            if t is None:
                t=ET.SubElement(run,'{http://schemas.openxmlformats.org/drawingml/2006/main}t')
            t.text=part
            p.append(run)
        body.append(p)

def build():
    verify_results()
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/make_fig_minh_hoa.py')],cwd=ROOT,check=True)
    with zipfile.ZipFile(TEMPLATE) as src:
        files={k:src.read(k) for k in src.namelist()}
    pr='ppt/presentation.xml'
    rels=links(files,pr)
    slides=[rels[item.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')]
            for item in ET.fromstring(files[pr]).find('{*}sldIdLst')]
    assert len(slides)==len(NOTES)==20
    md=['# Lời thuyết trình CSXA','Phạm Tuấn Dũng · 202414489 · Tuần 8–15']
    for i,path in enumerate(slides,1):
        slide=ET.fromstring(files[path])
        shapes={s.find('.//{*}cNvPr').get('id'):s for s in slide.findall('.//{*}sp')}
        for sid,value in TEXT.get(str(i),{}).items():
            write_text(shapes[sid].find("{*}txBody"),value)
        if str(i) in TABLES:
            rows=slide.findall('.//{*}tr')
            for row,values in zip(rows,TABLES[str(i)],strict=True):
                for cell,value in zip(row.findall('{*}tc'),values,strict=True):
                    write_text(cell.find('{*}txBody'),value,'table',{5:75,12:60,14:40,15:120,17:80,19:120}[i])
        rel=links(files,path)
        if i==4:
            image,=[f for f in rel.values() if f.startswith('ppt/media/')]
            assert image.endswith('.png')
            files[image]=FIG.read_bytes()
        if i==14:
            # Single-panel version of Table 22, retaining the original picture box.
            pic=next(q for q in slide.findall('.//{*}pic') if q.find('.//{*}cNvPr').get('id')=='13')
            pic.find('.//{*}cNvPr').set('descr','MAE trên ảnh gốc và chín biến đổi mô phỏng')
            image=rel[pic.find('.//{*}blip').get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')]
            files[image]=(FIG.parent/'fig26_slide.png').read_bytes()
        compact(slide,i,shapes)
        files[path]=xml(slide)
        note,=[f for f in rel.values() if f.startswith('ppt/notesSlides/')]
        root=ET.fromstring(files[note])
        body,=[s.find('{*}txBody') for s in root.findall('.//{*}sp') if s.find('.//{*}ph[@type="body"]') is not None]
        write_text(body,NOTES[i-1],'notes')
        files[note]=xml(root)
        title={1:'Lời chào',2:'Giới thiệu đề tài',3:'Nội dung báo cáo',20:'Lời cảm ơn và hỏi đáp'}.get(i,TEXT.get(str(i),{}).get('2',''))
        md.extend([f'## Slide {i} · {title}',NOTES[i-1]])
    with tempfile.TemporaryDirectory(dir=DIR) as td:
        target=Path(td)/OUT.name
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as dst:
            for path,content in files.items():
                dst.writestr(path,content)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
        os.replace(target,OUT)
    SCRIPT.write_text('\n\n'.join(md)+'\n',encoding='utf-8')
    print(OUT)

if __name__=='__main__':
    build()

