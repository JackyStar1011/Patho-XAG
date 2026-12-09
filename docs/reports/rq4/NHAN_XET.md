Nhận xét bằng mắt kết quả RQ4

1. Các con số chính (từ RQ4_REPORT.md)
τ = ‹...›; phương pháp thắng ‹X?› (‹tên›); deletion AUC trên val: X1 ‹›, X2 ‹›, X3 ‹›, X4 ‹›.
Test, phương pháp thắng: deletion AUC ‹› so với ngẫu nhiên ‹›; lợi thế ‹› (CI95 ‹›).
Dự đoán adenoma có ít nhất 1 bằng chứng: val ‹›, test ‹›.
Độ ổn định trên test: Spearman ‹›, IoU top-5 ‹›.
Đường tắt tự động: patch nền trong top-5 ‹› so với tỉ lệ nền của ROI ‹›; Grad-CAM trong patch rơi vào nền ‹›.
Ở σ 5 và 20, phương pháp thắng vẫn có deletion AUC thấp nhất: ‹có/không›.
Cờ cảnh báo: không có.
2. Sáu ca minh họa (figures/cases)
Ảnh	Nhóm	Bằng chứng nằm trên	Đưa vào báo cáo
‹tên file›	‹đúng adenoma / đúng normal / bất định / sai nhưng chấp nhận / thiếu mô›	‹mô tuyến / mô đệm / nền / mực›	‹có/không›
Ca chọn cho báo cáo: ‹3–4 tên file›, vì ‹...›.

3. Gán nhãn 50 patch bằng chứng
mo ‹›, nen ‹›, muc ‹›, artifact ‹›, khac ‹›; tỉ lệ đường tắt (nen + muc + artifact) ‹› (CI95 Wilson ‹›).
Nhận xét: ‹patch đường tắt có hay được đánh dấu V không; loại đường tắt hay gặp›.

4. Kết luận
‹RQ4 dùng được cho báo cáo và Engine; các hạn chế cần ghi›.