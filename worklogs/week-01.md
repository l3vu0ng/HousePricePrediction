# Nhật ký cá nhân Tuần 1 — Thiết kế và dựng nền tảng

| Tuần/ngày | Họ tên, MSSV | Vai trò | Đầu việc | Bắt đầu–kết thúc, múi giờ | Giờ thực | Kết quả hoặc vướng mắc | Commit/minh chứng |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| W1 / 09/12/2026 | Võ Lê Vương, 24110391 | Khảo sát hạ tầng | Buổi 1.1: Khảo sát AWS Learner Lab, xác định Account `339713166540`, Region `us-east-1`, VPC có 6 subnet, quyền `LabRole` và quota training/hosting. | UTC+7 (2 giờ thực) | 2 | Hoàn tất bảng khảo sát dịch vụ, Region, VPC và loại máy hỗ trợ. | `d18fdd8` · `docs/evidence/week1/01-vpc-subnets.png` |
| W1 / 09/12/2026 | Võ Lê Vương, 24110391 | Kiến trúc hệ thống | Buổi 1.2: Đối chiếu 6 đặc trưng Ames Housing và vẽ sơ đồ kiến trúc (luồng huấn luyện XGBoost và luồng dự đoán qua API Gateway → Lambda → Endpoint). | UTC+7 (1 giờ thực) | 1 | Hoàn tất sơ đồ kiến trúc Draw.io và PNG v1. | `270e859` · `docs/architecture/Week1_SoDoKienTruc.png` |
| W1 / 09/12/2026 | Võ Lê Vương, 24110391 | Thiết lập nền tảng | Buổi 1.3: Tạo bucket S3 riêng tư (`hpp-24110391-use1-280606`), tải `AmesHousing.csv`, tạo notebook `ml.t3.medium` gắn `LabRole`, gắn tag `Project`/`Owner` và gắn lifecycle `idle60` (`--time 3600`). | UTC+7 (3 giờ thực) | 3 | Hoàn tất S3, notebook, tags và CloudWatch ghi nhận `AUTOSTOP_CONFIGURED`. | `d18fdd8` · `02`–`06b` trong `docs/evidence/week1/` |
| W1 / 09/12/2026 | Võ Lê Vương, 24110391 | Kiểm thử & tổng hợp | Buổi 1.4: Chạy notebook đọc 2.930 dòng × 82 cột từ S3, ghi và đọc lại `data_check.json`, tổng hợp báo cáo và minh chứng Tuần 1. | UTC+7 (2 giờ thực) | 2 | Đọc/ghi S3 đạt 100%. Kiểm chứng thực thi tự dừng `idle60` đầy đủ được bổ sung ở commit `68c0dc6` (`06c`–`06e`, ghi nhận trong báo cáo Tuần 3). | `d8342ac`, `5f7763f`, `878c47e` · bổ sung `68c0dc6` |

**Tổng giờ thực tế Tuần 1:** 8 giờ.
