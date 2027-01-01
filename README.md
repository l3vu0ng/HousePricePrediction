# Dự đoán giá nhà với Amazon SageMaker

## Giới thiệu

HousePricePrediction là dự án cá nhân của **Võ Lê Vương (24110391)**, thuộc nhóm đề tài AI/ML và triển khai trên AWS Learner Lab tại `us-east-1` (Account `339713166540`). Dự án dùng bộ dữ liệu Ames Housing để dự đoán `SalePrice` (USD) từ sáu đặc trưng đầu vào thông qua Amazon SageMaker built-in XGBoost, AWS Lambda và Amazon API Gateway HTTP API (`AWS_IAM`).

## Kết quả mô hình chính thức (440 mẫu Test — `ames-v1-seed42`)

Artifact chính trên Amazon S3: `s3://hpp-24110391-use1-280606/models/run-20261217-114009/hpp-xgb-run-20261217-114009-d4/output/model.tar.gz` (training job `hpp-xgb-run-20261217-114009-d4`, `max_depth=4`, SHA-256 `de6344bd...`).

| Mô hình | Số mẫu test | RMSE (USD) | MAE (USD) | Giảm RMSE (USD) | Giảm MAE (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline — trung bình train (`$180,006.30`) | 440 | 87.377,78 | 62.274,93 | 0,00 | 0,00 |
| XGBoost — `hpp-xgb-run-20261217-114009-d4` | 440 | **29.955,39** | **20.379,00** | **57.422,39** | **41.895,93** |

## Dựng lại và thu hồi dịch vụ từ Git

Hạ tầng phục vụ dự đoán được tham số hóa tại [infra/serving_api_cfn.yaml](infra/serving_api_cfn.yaml), [infra/params.week4.json](infra/params.week4.json) và [infra/deploy_service.py](infra/deploy_service.py) (dùng `LabRole` có sẵn, bật API Gateway Access Log JSON đồng bộ `request_id`):

```bash
# 1. Chạy toàn bộ 31 ca kiểm thử đơn vị cục bộ
python -m unittest discover -s tests -v

# 2. Dựng tầng Lambda + HTTP API (AWS_IAM) + Access Log bằng CloudFormation
python infra/deploy_service.py --params infra/params.week4.json deploy-api

# 3. Tạo SageMaker Real-Time Endpoint (1 x ml.m5.large) và chờ InService
python infra/deploy_service.py --params infra/params.week4.json deploy-endpoint

# 4. Xóa ngay Endpoint/Config/Model sau kiểm thử hoặc demo (giữ artifact S3)
python infra/deploy_service.py --params infra/params.week4.json teardown-endpoint

# 5. Thu hồi stack CloudFormation / API / Lambda tạm cuối phiên
python infra/deploy_service.py --params infra/params.week4.json teardown-api
```

## Công nghệ sử dụng

| Công nghệ | Vai trò trong dự án |
| --- | --- |
| Python, pandas, Boto3, JupyterLab | Xử lý dữ liệu, đánh giá mô hình, kiểm thử toàn tuyến trên `ml.t3.medium`. |
| Amazon S3 | Lưu dữ liệu gốc, các tập `ames-v1-seed42`, artifact `model.tar.gz` và báo cáo. |
| Amazon SageMaker & built-in XGBoost | Huấn luyện (`1 × ml.m5.large`) và triển khai real-time endpoint (`1 × ml.m5.large`). |
| CloudFormation, Lambda & API Gateway | Dựng lại hạ tầng từ Git, xác thực `AWS_IAM`, kiểm tra payload và đồng bộ `request_id`. |
| CloudWatch Logs/Metrics & CloudTrail | Đối chiếu Access Log/Lambda Log theo `request_id`, tra `Invocations`/`ModelLatency` và xác minh `StopNotebookInstance`. |

## Mục lục sản phẩm theo tuần

| Tuần | Nội dung và đường dẫn chính |
| --- | --- |
| Tuần 1 | [Sơ đồ kiến trúc](docs/architecture/), [Minh chứng tuần 1](docs/evidence/week1/), [Notebook 01](notebooks/01_week1_foundation.ipynb), [Báo cáo Tuần 1](docs/reports/Week1/24110391_VoLeVuong_Week1.docx). |
| Tuần 2 | [Data prep](src/data_prep.py), [Feature schema](src/feature_schema.json), [Modeling utils](src/modeling_utils.py), [Lambda handler](src/lambda_predict/handler.py), [SigV4 client](src/api_client.py), [Notebooks 02–05](notebooks/), [Minh chứng tuần 2](docs/evidence/week2/), [Báo cáo Tuần 2](docs/reports/Week2/24110391_VoLeVuong_Week2.docx). |
| Tuần 3 | [Evaluation module](src/evaluation.py), [CloudFormation & CLI](infra/), [Notebooks 06–07](notebooks/), [predictions_test.csv & biểu đồ](reports/week3/), [Minh chứng tuần 3](docs/evidence/week3/), [Báo cáo Tuần 3](docs/reports/Week3/24110391_VoLeVuong_Week3.docx). |
| Tuần 4 | [Notebooks 08–09](notebooks/), [Cost audit E06](src/cost_audit.py), [Kết quả nghiệm thu](reports/week4/week4_acceptance_report.json), [Đối soát chi phí E06](reports/week4/e06_cost_resource_audit.json), [Minh chứng tuần 4](docs/evidence/week4/), [Worklogs 4 tuần (37/37 giờ)](worklogs/), [Báo cáo Tuần 4](docs/reports/Week4/24110391_VoLeVuong_Week4.docx), [Video Demo sản phẩm (05:57 — Google Drive)](https://drive.google.com/drive/folders/1lW-7bFGPY9vxGdAmmB4KpG2aw6rtec4d?usp=sharing). |
