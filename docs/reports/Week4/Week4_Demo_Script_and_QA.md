# Kịch bản Video Demo (≤ 10 phút), Bộ câu hỏi Vấn đáp & Lộ trình bàn giao Tuần 4

**Sinh viên:** Võ Lê Vương · **MSSV:** 24110391 · **Region:** `us-east-1` · **Account:** `339713166540`  
**Mô hình chốt:** `hpp-xgb-run-20261217-114009-d4` (`sagemaker-xgboost:1.7-1`, `max_depth=4`, SHA-256 `de6344bd09eed9687d4c04707b7acb1f83d414d66edf1bff27398f1764a16f47`)

---

## Phần 1 — Kịch bản quay Video Demo cá nhân (9 phút 30 giây, tối đa 10:00)

### 1.1. Checklist chuẩn bị trước khi bấm quay (không để endpoint chạy lúc biên tập)

- [ ] Đóng các tab không liên quan, phóng to font terminal/browser `125%` để đọc rõ `request_id`, JSON và loại máy.
- [ ] Mở sẵn các tab theo thứ tự chuyển màn hình:
  1. Sơ đồ kiến trúc [Week1_SoDoKienTruc.png](../../architecture/Week1_SoDoKienTruc.png)
  2. SageMaker Console → Training jobs (`hpp-xgb-run-20261217-114009-d4` ở trạng thái `Completed`) & S3 bucket `hpp-24110391-use1-280606`
  3. Biểu đồ [actual_vs_predicted_test.png](../../../reports/week3/actual_vs_predicted_test.png) & `reports/week3/test_evaluation_summary.json`
  4. SageMaker Console → Endpoints (để thấy `hpp-24110391-endpoint-w4` `InService`, `1 × ml.m5.large`)
  5. Notebook `notebooks/08_week4_acceptance_and_demo.ipynb` (đã chạy sẵn **Phần A → Cell 1, Cell 2, Cell 3** sát giờ quay để endpoint vừa đạt `InService`; con trỏ đặt ở **Cell 8**)
  6. CloudWatch Logs → Log groups (`/aws/apigateway/hpp-24110391-http-api-w4` và `/aws/lambda/hpp-24110391-predict-w4`)
  7. GitHub repo `https://github.com/l3vu0ng/HousePricePrediction` và `worklogs/`
- [ ] Che/ẩn AWS credentials, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` trước khi quay.

### 1.2. Bảng phân đoạn chi tiết (tổng 09:30 ≤ 10:00)

| Mốc thời gian | Thời lượng | Màn hình & thao tác | Nội dung thuyết minh ngắn gọn |
| --- | ---: | --- | --- |
| `00:00–01:00` | 1:00 | Sơ đồ `Week1_SoDoKienTruc.png` + đầu ra Cell 1 (Account ID, Region, giờ UTC, commit SHA) | Giới thiệu bài toán dự đoán giá bán nhà tại Ames, Iowa từ 6 đặc trưng; phạm vi cá nhân; chỉ rõ luồng huấn luyện 1 lần (S3 → Training Job → `model.tar.gz`) và luồng phục vụ mỗi request (Client ký SigV4 → HTTP API → Lambda → Endpoint `ml.m5.large`). |
| `01:00–03:00` | 2:00 | S3 bucket + `src/feature_schema.json` + SageMaker Console Training job `hpp-xgb-run-20261217-114009-d4` | Chỉ 3 prefix dữ liệu `ames-v1-seed42` (2.050 train / 439 val / 440 test, chia theo `PID`, seed 42), 6 cột đầu vào và vị trí nhãn cột đầu không header. Chỉ job `Completed` (`134s` billable, `ml.m5.large`), SHA-256 `model.tar.gz` khớp `de6344bd...`. |
| `03:00–04:30` | 1:30 | `actual_vs_predicted_test.png` + bảng chỉ số từ `test_evaluation_summary.json` | Đọc kết quả 440 mẫu test: Baseline (`$180,006.30`) có `RMSE $87,377.78`, `MAE $62,274.93`; XGBoost đạt `RMSE $29,955.39` (giảm `$57,422.39`), `MAE $20,379.00` (giảm `$41,895.93`). Phân tích nhanh 1 mẫu sai số lớn nhất `PID 0528164060` (thực `$615,000` vs dự đoán `$432,057.72`, thiếu đặc trưng hoàn thiện/vị trí cao cấp). |
| `04:30–07:00` | 2:30 | SageMaker Endpoints Console (`1 × ml.m5.large`, `InService`) → **chạy Cell 8** trong Notebook 08 | Xác nhận endpoint đang `InService` với `1 × ml.m5.large`. Gửi request thật hợp lệ (6 trường → `HTTP 200`, đọc rõ giá dự đoán, độ trễ, `request_id`) và 1 request sai (`overall_quality=11`, thiếu `garage_cars` → `HTTP 400`, dừng ở Lambda trước khi gọi endpoint). |
| `07:00–08:15` | 1:15 | **Chạy Cell 9** trong Notebook 08 + chuyển sang tab CloudWatch Logs & SageMaker Endpoints Console | **Xóa endpoint ngay trong video** (`teardown_endpoint`, đọc giờ yêu cầu xóa UTC). Trong lúc xác nhận xóa, tra `request_id` của ca `200` và `400` trên CloudWatch Access Log & Lambda Log. Cuối đoạn quay rõ kết quả `list_endpoints(...) -> []` và console không còn endpoint `hpp-24110391-endpoint-w4`. |
| `08:15–09:30` | 1:15 | Kết quả E06 (`e06_cost_resource_audit.json` hoặc bảng tổng hợp), cấu hình `idle60`, GitHub repo, `worklogs/` | Tóm tắt tối ưu chi phí (tự dừng notebook `idle60` đã kiểm chứng `StopNotebookInstance` trên CloudTrail, xóa endpoint ngay sau demo, đối soát E06 theo Region `us-east-1`/`us-west-2` và nhãn `Project`/`Owner`), dẫn 4 worklog và khai báo công cụ AI hỗ trợ. |

### 1.3. Thao tác thu hồi ngay sau khi tắt quay

- [ ] Chạy **Cell 10** trong `notebooks/08_week4_acceptance_and_demo.ipynb` để xóa sạch CloudFormation stack `hpp-24110391-serving-w4`, HTTP API, Lambda và lưu `reports/week4/week4_demo_run_log.json` (local + S3).
- [ ] Xác nhận `final_status`: `endpoints == []`, `apis == []`, `lambda == None`.
- [ ] Tắt SageMaker Notebook Instance nếu chưa chuyển sang Buổi 4.4 ngay.

---

## Phần 2 — Bộ 8 câu hỏi & trả lời tập vấn đáp (Buổi 4.2)

### Câu 1: Vì sao phải chia train / validation / test theo `PID` và chốt artifact trước khi mở tập test?
- Trong dữ liệu **Ames Housing** (2.930 dòng × 82 cột, loại 1 dòng thiếu `Garage Cars` là `PID 0910201180`, còn 2.929 dòng), nếu cùng một bất động sản (`PID`) lọt vào cả train và test sẽ gây **rò rỉ dữ liệu (data leakage)** làm sai số lạc quan giả.
- Chia theo `PID` với `seed=42` tạo `2.050` train (70%), `439` validation (15%), `440` test (15%) và kiểm tra giao từng cặp `PID` bằng 0.
- Tập **validation** dùng để chọn giữa `max_depth=4` (`val RMSE $27,446.06`, `MAE $18,880.97`, `134s`) và `max_depth=6` (`val RMSE $28,550.68`, `MAE $19,424.86`, `144s`). Sau khi chốt artifact `hpp-xgb-run-20261217-114009-d4` (`de6344bd...`) ở Tuần 2, tập **test (440 mẫu)** mới được mở đúng 1 lần ở Tuần 3 để đo khách quan (`RMSE $29,955.39`, `MAE $20,379.00`).

### Câu 2: Vì sao phải xếp đúng thứ tự 6 cột CSV qua `src/feature_schema.json`?
- Container **SageMaker built-in XGBoost** nhận dữ liệu `text/csv` **không có header**: khi train nhãn `SalePrice` nằm ở cột đầu (7 cột); khi suy luận chỉ gửi 6 cột đặc trưng theo đúng vị trí.
- Model chỉ học theo chỉ số vị trí cột (`f0..f5`), không biết tên trường JSON. Dùng chung `src/feature_schema.json` giúp cả notebook huấn luyện lẫn Lambda xếp đúng thứ tự `living_area_sqft, lot_area_sqft, overall_quality, year_built, full_bath, garage_cars`. Nhờ vậy, khi gửi JSON **đảo ngược thứ tự khóa**, 3 đường suy luận (Notebook / Endpoint / API) vẫn khớp nhau tuyệt đối `$124,699.75` (sai lệch `0,0000 USD <= 0,01 USD`).

### Câu 3: Vì sao notebook đã dừng (`Stopped`) rồi nhưng vẫn phải xóa SageMaker Endpoint?
- Notebook Instance (`ml.t3.medium`) và SageMaker Real-Time Endpoint (`ml.m5.large`) là **hai tài nguyên compute độc lập**, tính phí theo giờ riêng biệt (`$0.05/h` cho notebook vs `$0.115/h` cho endpoint tại `us-east-1`).
- Notebook chỉ là môi trường chạy mã; khi tắt notebook, endpoint vẫn chạy 24/7 ở trạng thái `InService` chờ HTTP request và tiếp tục phát sinh phí. Do đó phải gắn `idle60` (`--time 3600`) cho notebook **và** luôn xóa endpoint ngay sau mỗi phiên kiểm thử/demo (thứ tự: `DeleteEndpoint` → `DeleteEndpointConfig` → `DeleteModel`), giữ lại `model.tar.gz` trên S3 để dựng lại nhanh.

### Câu 4: Phân tích 5 mẫu sai số lớn nhất trên 440 mẫu test (`reports/week3/test_evaluation_summary.json`)
| # | PID | Thực tế (USD) | XGBoost (USD) | Sai số (USD) | Đặc điểm & nhận xét |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `0528164060` | 615,000.00 | 432,057.72 | -182,942.28 | `Gr Liv Area=2470`, `Lot=12720`, `Qual=10`, `Year=2003`, `FullBath=1`, `Garage=3`. Nhà hạng sang (`Qual=10`) hiếm gặp nên mô hình dự đoán thấp hơn nhiều (chưa có biến vị trí/hoàn thiện nội thất/tầng hầm). |
| 2 | `0527252070` | 392,000.00 | 216,472.36 | -175,527.64 | `Gr Liv Area=1419`, `Lot=8089`, `Qual=8`, `Year=2007`, `FullBath=2`, `Garage=2`. Diện tích trên mặt đất vừa phải nhưng giá thực rất cao (có thể do tầng hầm hoàn thiện/khu phố cao cấp không có trong 6 đặc trưng). |
| 3 | `0528118110` | 300,000.00 | 431,333.34 | +131,333.34 | `Gr Liv Area=2206`, `Lot=13975`, `Qual=9`, `Year=2005`, `FullBath=2`, `Garage=3`. Chỉ số 6 đặc trưng gần nhóm nhà cao cấp nên mô hình định giá cao hơn giao dịch thực. |
| 4 | `0535126180` | 129,000.00 | 252,717.19 | +123,717.19 | `Gr Liv Area=2380`, `Lot=18450`, `Qual=6`, `Year=1965`, `FullBath=2`, `Garage=2`. Diện tích lớn nhưng nhà xây năm 1965; 6 biến không phản ánh tình trạng xuống cấp hoặc yếu tố bán gấp. |
| 5 | `0528366050` | 430,000.00 | 321,669.00 | -108,331.00 | `Gr Liv Area=3228`, `Lot=12692`, `Qual=8`, `Year=1992`, `FullBath=3`, `Garage=2`. Diện tích rất lớn thuộc phân khúc `> $250,000`, nơi dữ liệu huấn luyện thưa hơn. |

Theo phân khúc giá test: `< $150,000` (187 mẫu, `RMSE $22,071.05`, `MAE $15,253.95`), `$150,000–$250,000` (181 mẫu, `RMSE $23,238.66`, `MAE $18,196.36`), `> $250,000` (72 mẫu, `RMSE $53,487.19`, `MAE $39,176.82`).

### Câu 5: Vì sao `RMSE ($29,955.39)` cao hơn rõ rệt so với `MAE ($20,379.00)`?
- `MAE` tính trung bình trị tuyệt đối sai số nên mỗi căn nhà lệch đóng góp tuyến tính. `RMSE` bình phương sai số trước khi lấy trung bình và căn bậc hai, nên các ngoại lệ lớn ở phân khúc `> $250,000` (như `-182,942 USD` và `-175,528 USD`) bị phạt nặng hơn nhiều.

### Câu 6: Vì sao ca `HTTP 503` sau khi xóa endpoint không làm tăng chỉ số Lambda `Errors`?
- Trong `src/lambda_predict/handler.py`, khối `try/except` chủ động bắt `ClientError` (`ValidationError` khi endpoint không còn tồn tại), ghi structured log `"event": "predict_endpoint_error"` kèm `request_id` và **trả về HTTP response JSON `503` sạch** (không ném ngoại lệ ra ngoài Lambda runtime).
- Vì Lambda thực thi hàm không crash/timeout, AWS ghi nhận Lambda `Errors = 0` dù API Gateway Access Log ghi `status = 503`. Đây là lý do Tuần 3 luôn đối chiếu **cả** Access Log theo `request_id` và Lambda/SageMaker metrics.

### Câu 7: Vì sao dự án dùng `LabRole`, xác thực `AWS_IAM` + SigV4 và không tạo IAM Role mới?
- AWS Learner Lab giới hạn quyền tạo IAM User/Role nên toàn bộ tài nguyên (SageMaker, Lambda, CloudFormation) tái sử dụng `arn:aws:iam::339713166540:role/LabRole` có sẵn.
- Route `POST /predict` bật `AuthorizationType: AWS_IAM` để đảm bảo request không ký bị chặn ngay tại API Gateway (`HTTP 403`, không gọi Lambda, không tốn chi phí compute). Điều này đã được chứng minh bằng `request_id = I7Nx9g3JoAMEJYQ=` ở Tuần 3 (có Access Log `403`, không có Lambda Log).

### Câu 8: Dự án đã tối ưu chi phí và đối soát E06 theo Region & nhãn như thế nào?
- **Tối ưu chi phí:** 1 notebook `ml.t3.medium` gắn `idle60` (`StopNotebookInstance` đã xác minh qua CloudTrail Event ID `3d71eeaa-b86c-4494-892e-627a8d078437`), 0 EC2 tự quản, không dựng NAT Gateway, huấn luyện nhanh trên `ml.m5.large` (`134s + 144s = 278s`), và luôn thu hồi endpoint ngay sau kiểm thử/demo (Tuần 2: `6,6` phút; Tuần 3: `7,6` phút).
- **Đối soát E06:** Mô-đun `src/cost_audit.py` và `notebooks/09_week4_cost_audit_e06.ipynb` kiểm kê cả `us-east-1` (Region chính) và `us-west-2` (Region phụ), lọc theo nhãn `Project=HousePricePrediction` và `Owner=24110391` qua Resource Groups Tagging API, thử truy vấn Cost Explorer (`ce:GetCostAndUsage`, có fallback minh bạch nếu Learner Lab chặn quyền), đồng thời tách rõ chi phí chờ/deploy vs active của từng phiên endpoint và đối chiếu số dư Learner Lab đầu/cuối kỳ.

---

## Phần 3 — Quy ước minh chứng `docs/evidence/week4/` & lộ trình commit theo từng buổi

Thực hiện đúng lưu ý của giảng viên (**commit theo tiến độ từng buổi, không gộp hết vào 1 ngày**):

1. **Buổi 4.1 (commit dự kiến nộp + kiểm thử tổng thể):**
   - Commit mã nguồn chuẩn bị Tuần 4 (`infra/deploy_service.py`, `infra/params.week4.json`, `src/cost_audit.py`, `notebooks/08_*`, `notebooks/09_*`, `tests/test_week4_readiness.py`, `worklogs/week-01..04.md`, `Week4_Demo_Script_and_QA.md`) và `git push`.
   - Chạy **Phần A** của `notebooks/08_week4_acceptance_and_demo.ipynb` trên AWS Learner Lab đúng trên commit đó.
   - Chụp ảnh minh chứng lưu `docs/evidence/week4/01a-..` đến `01d-..` (gồm Account ID, Region, UTC, commit SHA, bảng 3-way parity, `list_endpoints == []`, CloudWatch correlation).
   - Commit kết quả (`reports/week4/week4_acceptance_report.json` + ảnh `01*`).
2. **Buổi 4.2 (báo cáo & vấn đáp):**
   - Hoàn thiện bản nháp báo cáo tổng kết cuối đợt & tập vấn đáp 8 câu hỏi ở Phần 2; commit cập nhật báo cáo/worklog 4.2.
3. **Buổi 4.3 (quay video demo ≤ 10 phút):**
   - Dựng endpoint sát giờ quay → quay `00:00–09:30` (có xóa endpoint ở `07:00–08:15`) → tắt quay → chạy Cell 10 thu hồi stack API/Lambda.
   - Lưu ảnh minh chứng `docs/evidence/week4/02a-..` (trạng thái endpoint `InService` lúc demo, trạng thái sau xóa `[]`, ảnh thumbnail/thời lượng video ≤ 10 phút) và commit `reports/week4/week4_demo_run_log.json` + ảnh `02*`.
4. **Buổi 4.4 (đối soát E06 & bàn giao cuối):**
   - Đọc số dư Learner Lab cuối kỳ, chạy `notebooks/09_week4_cost_audit_e06.ipynb`, lưu ảnh console chi phí/số dư & trạng thái tài nguyên sạch (`docs/evidence/week4/03a-..`), commit `reports/week4/e06_cost_resource_audit.json`, cập nhật commit bàn giao vào `README.md`, xuất báo cáo tổng kết `.docx` cuối đợt và mở thử link Git/video với quyền người xem.
