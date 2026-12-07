# Hướng dẫn chạy hệ thống từ đầu đến cuối (phiên bản 10, Python 3.10)

Tài liệu này hướng dẫn từng bước: cài đặt, chuẩn bị dữ liệu ADNI, chạy lại toàn bộ phân tích (gồm các phân tích bổ sung
theo phản biện), chạy ứng dụng Streamlit và ứng dụng web, đóng gói bản phát hành. Các lệnh được viết cho **Windows
(PowerShell)**; lệnh tương ứng cho Linux/macOS nằm ngay bên dưới mỗi khối.

Có hai cách dùng:

- **Cách A – chỉ chạy ứng dụng** (không cần dữ liệu ADNI): làm Bước 1, 2, 3 rồi nhảy tới Bước 8 và 9. Thư mục
  `system/runs/` đã có sẵn mô hình và kết quả.
- **Cách B – tái lập toàn bộ kết quả của báo cáo**: làm tuần tự Bước 1 → 10.

---

## Mục lục

1. Yêu cầu phần mềm
2. Cấu trúc thư mục
3. Tạo môi trường Python 3.10 và cài thư viện
4. Chuẩn bị dữ liệu ADNI (chia 80/20)
5. Chạy kiểm thử
6. Chạy pipeline phân tích (train → validation → uncertainty → evaluate → supplementary → report)
7. Đọc kết quả: tệp nào ứng với bảng nào trong báo cáo
8. Chạy ứng dụng Streamlit
9. Chạy ứng dụng web (FastAPI + Next.js)
10. Đóng gói bản phát hành không kèm dữ liệu
11. Xử lý lỗi thường gặp
12. Ghi chú về tái lập và dữ liệu

---

## 1. Yêu cầu phần mềm

| Phần mềm | Phiên bản | Dùng cho | Ghi chú |
| --- | --- | --- | --- |
| Python | **3.10.x** (3.10 đến 3.13 đều chạy được) | toàn bộ hệ thống | Windows: cài từ python.org, tích **“Add python.exe to PATH”** và **“py launcher”** |
| Node.js | 20 trở lên | giao diện web | chỉ cần cho Bước 9 |
| pnpm | 9 trở lên | giao diện web | `npm install -g pnpm` (hoặc `corepack enable`) |
| Dung lượng trống | khoảng 3 GB | dữ liệu ADNI, môi trường ảo, `node_modules` | |
| RAM | 8 GB | phân tích chính (20 lần rút nhãn) dùng khoảng 3–4 GB | |
| XeLaTeX + pandoc | tùy chọn | chỉ cho `build_report.py` (báo cáo LaTeX cũ) | không cần cho báo cáo Word |

Kiểm tra phiên bản:

```powershell
py -3.10 --version        # Python 3.10.x
node --version            # v20.x hoặc mới hơn (chỉ cần cho web)
pnpm --version
```

Linux/macOS:

```bash
python3.10 --version
node --version && pnpm --version
```

> Nếu máy có nhiều bản Python, luôn gọi đúng `py -3.10` (Windows) hoặc `python3.10` (Linux/macOS) khi tạo môi trường
> ảo. Sau khi tạo xong, mọi lệnh đều chạy bằng Python bên trong môi trường ảo nên không cần quan tâm bản mặc định.

---

## 2. Cấu trúc thư mục

Giải nén gói mã nguồn vào một thư mục có **đường dẫn ngắn, không dấu, không khoảng trắng**, ví dụ `C:\ALZ` (Windows)
hoặc `~/ALZ` (Linux/macOS). Đường dẫn dài hoặc có dấu tiếng Việt dễ gây lỗi trên Windows.

```
Alzheimer/
├── HUONG_DAN_CHAY.md         ← tài liệu này
├── system/                   ← hệ thống Python: dữ liệu, mô hình, phân tích, ứng dụng Streamlit
│   ├── config/protocol.json  ← giao thức đã khóa (chân trời, cửa sổ, thiết kế CV, quy tắc quyết định)
│   ├── data/partition.csv    ← phân hoạch 80/20 đã đóng băng (chỉ có số RID và phía chia)
│   ├── mci_risk/             ← thư viện (dữ liệu, mô hình, đánh giá, CV, ứng dụng)
│   ├── runs/                 ← mô hình đã khớp và kết quả tổng hợp
│   ├── tests/                ← kiểm thử tự động (pytest)
│   ├── split_dataset.py  train.py  validation.py  uncertainty.py
│   ├── evaluate.py  supplementary.py  report.py  build_report.py  make_release.py
│   └── app.py                ← ứng dụng Streamlit
├── web/                      ← ứng dụng web
│   ├── backend/              ← FastAPI (dùng lại thư viện mci_risk)
│   └── app/ components/ lib/ ← giao diện Next.js
└── evaluate/                 ← notebook khám phá dữ liệu (không bắt buộc)
```

Từ đây trở đi, `C:\ALZ\Alzheimer` được gọi là **thư mục gốc**.

---

## 3. Tạo môi trường Python 3.10 và cài thư viện

Một môi trường ảo dùng chung cho hệ thống, kiểm thử và backend web.

**Windows (PowerShell):**

```powershell
cd C:\ALZ\Alzheimer\system
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r ..\web\backend\requirements.txt
```

**Linux/macOS:**

```bash
cd ~/ALZ/Alzheimer/system
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt -r ../web/backend/requirements.txt
```

Kiểm tra cài đặt:

```powershell
.\.venv\Scripts\python.exe -c "import numpy, pandas, scipy, sklearn, streamlit, fastapi; print('OK', pandas.__version__)"
```

Ghi chú:

- Không cần “activate” môi trường ảo: gọi thẳng `.\.venv\Scripts\python.exe` tránh lỗi chính sách thực thi của
  PowerShell. Nếu muốn activate: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi `.\.venv\Scripts\Activate.ps1`.
- `requirements-dev.txt` đã gồm `requirements.txt` (numpy, pandas < 3, scipy, scikit-learn, streamlit, plotly), pytest,
  ruff, matplotlib và python-docx.
- Trong các bước sau, `python` nghĩa là `.\.venv\Scripts\python.exe` (Windows) hoặc `.venv/bin/python` (Linux/macOS),
  và mọi lệnh chạy **trong thư mục `system`** trừ khi ghi khác.

---

## 4. Chuẩn bị dữ liệu ADNI (chia 80/20)

Bỏ qua bước này nếu chỉ chạy ứng dụng (Cách A).

### 4.1. Lấy dữ liệu

Dữ liệu ADNI không được phân phối lại theo thỏa thuận sử dụng dữ liệu, nên gói mã nguồn không chứa dữ liệu. Dùng tệp
`ADNI_Alzheimer_Dataset_gốc.zip` của nhóm (hoặc tải từ https://adni.loni.usc.edu). Giải nén vào một thư mục có tên
**không dấu**, ví dụ `C:\ALZ\ADNI_goc`. Bên trong cần có các bảng CSV sau (vị trí thư mục con không quan trọng, chương
trình tự tìm):

| Bắt buộc | Tùy chọn |
| --- | --- |
| `DXSUM.csv`, `MMSE.csv`, `FAQ.csv`, `ADAS.csv`, `NEUROBAT.csv`, `PTDEMOG.csv`, `UCSFFSX7.csv` | `FOXLABBSI.csv` (phân tích S2b), `All_Subjects_Structural_MRI_Images.csv` (phân tích S10), `DATADIC.csv` |

Mỗi bảng chỉ được xuất hiện **một lần** trong thư mục (nếu có hai tệp `DXSUM.csv` ở hai thư mục con, chương trình báo
lỗi “Expected exactly one DXSUM.csv”).

### 4.2. Chia dữ liệu theo phân hoạch đã đóng băng

```powershell
python split_dataset.py C:\ALZ\ADNI_goc data\train data\test
```

```bash
python split_dataset.py ~/ALZ/ADNI_goc data/train data/test
```

Kết quả mong đợi (dòng cuối): `Train: 4073 RID · Test: 1020 RID`. Hai thư mục `data/train` và `data/test` phải chưa tồn
tại hoặc đang trống. Phép chia dùng `data/partition.csv` (4.020 RID train, 1.006 RID test) và hàm băm cố định cho RID chỉ
có ở bảng phụ, nên lần nào chạy cũng cho cùng kết quả; chương trình dừng nếu một RID xuất hiện ở cả hai phía.

> Không sửa, không chia sẻ `data/train`, `data/test` và các tệp ở mức người tham gia trong `runs/`
> (`train_inputs.csv`, `train_landmarks.csv`, `conflicts.csv`, `runs/cv/*_oof.csv.gz`).

---

## 5. Chạy kiểm thử

```powershell
python -m pytest
```

Kết quả mong đợi khi **có** dữ liệu ADNI và đã chạy `train.py`: khoảng **103 kiểm thử, tất cả đạt** (0 failed; có thể có
1 kiểm thử bỏ qua). Khi **chưa có** dữ liệu, các kiểm thử cần dữ liệu tự động bỏ qua (`skipped`), số còn lại phải đạt.

Kiểm tra định dạng mã (không bắt buộc): `python -m ruff check .`

Kiểm thử của backend web (chạy trong thư mục `web`):

```powershell
cd ..\web
..\system\.venv\Scripts\python.exe -m pytest backend
cd ..\system
```

Kết quả mong đợi: 11 passed khi đã có dữ liệu và đã chạy `train.py`; nếu chưa, một vài kiểm thử được bỏ qua (`skipped`).

---

## 6. Chạy pipeline phân tích

Chạy lần lượt, **đúng thứ tự**, trong thư mục `system`. Thời gian đo trên máy 2 nhân CPU; máy 4–8 nhân nhanh hơn.

| Bước | Lệnh | Thời gian | Kết quả chính |
| --- | --- | --- | --- |
| 6.1 | `python train.py` | ~1 phút | tham số tiền xử lý, hai bộ mô hình, phân bố nguy cơ, kiểm toán dữ liệu |
| 6.2 | `python validation.py` | ~1–1,5 giờ | 18 phân tích CV (chính, L1, S1–S11, theo mô hình) trong `runs/cv/` |
| 6.3 | `python uncertainty.py` | ~5 phút | bootstrap 200 lần cho khoảng 95% của từng bệnh nhân |
| 6.4 | `python evaluate.py data/test` | ~5 phút | đánh giá tập test 20% (mô hình đóng băng) |
| 6.5 | `python supplementary.py` | ~25–30 phút | phân tích bổ sung theo phản biện, `runs/supplementary/` |
| 6.6 | `python report.py` | vài giây | `summary.json`, `sensitivity_summary.csv` |

### 6.1. Huấn luyện

```powershell
python train.py
```

Tạo/ghi đè trong `runs/`: `preprocessing.json`, `models.json` (bộ ghép cặp M0–M3 trên 558 người, 1.176 mốc),
`secondary_models.json` (bộ theo dữ liệu hiện có, dùng trong ứng dụng), `cohort_risk.json`, `coverage.csv`,
`data_audit.json`; và các tệp ở mức người tham gia (chỉ lưu tại máy). Màn hình in bảng coverage: M0 865 người, M1 811,
M2 604, M3 558.

Nếu chỉ cần các bảng nhóm nghiên cứu cho ứng dụng mà **không** muốn khớp lại mô hình: `python train.py --inputs-only`.

### 6.2. Kiểm định chéo

Chạy tất cả (khuyến nghị để tái lập báo cáo):

```powershell
python validation.py
```

Hoặc chạy từng phần (hữu ích khi máy yếu hoặc muốn thử nhanh):

```powershell
python validation.py --only main S11      # phân tích chính (kèm 20 lần rút nhãn) và S11, ~10–15 phút
python validation.py --only L1 S1 S2a     # một vài phân tích độ nhạy
python validation.py --repeats 2 --only main   # chạy thử 2 lần lặp (vài phút), KHÔNG dùng để báo cáo
python validation.py --workers 4          # dùng 4 tiến trình nếu máy có ≥ 4 nhân và ≥ 16 GB RAM
```

Mỗi phân tích ghi ba tệp `runs/cv/<tên>_metrics.csv`, `_deltas.csv`, `_info.json`. Phân tích chính ghi thêm
`main_oof.csv.gz` (dự báo ngoài fold, chỉ lưu tại máy, cần cho Bước 6.5), `S9_mri_age_subgroups.csv` và
`label_draws_spread.csv`. Cảnh báo “lambda chosen at the edge of the grid” không xuất hiện với giao thức hiện tại; nếu
xuất hiện nghĩa là dữ liệu khác với dữ liệu của báo cáo.

### 6.3. Bootstrap cho khoảng 95% cá nhân

```powershell
python uncertainty.py
```

Ghi `bootstrap_paired.json` và `bootstrap_secondary.json`. Ứng dụng dùng các tệp này để hiện khoảng 95%; thiếu chúng
ứng dụng vẫn chạy nhưng chỉ hiện ước lượng điểm.

### 6.4. Đánh giá tập test

```powershell
python evaluate.py data\test
```

Chương trình dừng nếu một RID có trong cả train và test. Ghi `test_metrics.csv`, `test_deltas.csv` (có thêm dòng
`M3 − M2 [draws]` với 50 lần rút nhãn), `test_calibration.csv`, `test_coverage.csv`, `test_info.json`,
`test_label_draws_spread.csv`. Chỉ kết quả tổng hợp được lưu.

### 6.5. Phân tích bổ sung theo phản biện

```powershell
python supplementary.py            # mặc định đọc data\test
python supplementary.py D:\khac\test   # nếu tập test nằm ở nơi khác
```

Cần đã chạy 6.1, 6.2 (ít nhất `--only main`) và 6.4. Ghi vào `runs/supplementary/`:

| Tệp | Nội dung |
| --- | --- |
| `s11_audit.json` | số ngày có ảnh 1,5T và 3T cùng ngày; số mốc đổi ảnh/đổi chuỗi khi chỉ dùng ảnh đến mốc (train, test) |
| `s11_test_deltas.csv` | M3 − M2 trên test với mô hình cuối khớp lại theo quy tắc S11 |
| `population.json` | nhóm giữ (đủ M3) và nhóm bị loại: lý do loại, đặc điểm, Turnbull 1–3 năm (train, test); so sánh ở mức mốc |
| `calibration_slopes.csv` | slope hiệu chuẩn theo 5 cách tính, CV và test |
| `recalibration.json` | slope tái hiệu chuẩn mức cá nhân của M0–M3 (CV theo fold; test kèm KTC bootstrap) |

### 6.6. Tổng hợp

```powershell
python report.py
```

In ra kết luận theo quy tắc khóa trước cho CV và test, và ghi `runs/summary.json`, `runs/sensitivity_summary.csv`
(gồm cả S11 và dòng “S6 · onset drawn 20 times from M0”).

### 6.7. (Tùy chọn) Báo cáo LaTeX cũ

`python build_report.py` dựng lại báo cáo LaTeX phiên bản 8 trong `docs/` (cần XeLaTeX với font TeX Gyre Termes và
pandoc). Báo cáo này **không** có các mục 7.8–7.12; bản chính hiện nay là báo cáo Word đã sửa theo phản biện.

---

## 7. Đọc kết quả: tệp nào ứng với bảng nào trong báo cáo

| Báo cáo (bản Word đã sửa) | Tệp |
| --- | --- |
| Bảng 7 (tỷ số nguy cơ) | `runs/models.json` |
| Bảng 8 (hiệu năng CV) | `runs/cv/main_metrics.csv` (scope `random`) |
| Bảng 9 (ma trận nhầm lẫn) | các cột `cm_*` trong `runs/cv/main_metrics.csv` |
| Bảng 10 (chênh lệch ghép cặp) | `runs/cv/main_deltas.csv`, `runs/test_deltas.csv` |
| Bảng 11 (test, bộ dữ liệu hiện có) | `runs/test_metrics.csv`, `runs/test_coverage.csv`, `runs/cv/SEC_*_metrics.csv` |
| Bảng 12 (điều kiện của quy tắc) | suy ra từ các cột KTC trong `main_deltas.csv`, `test_deltas.csv` |
| Bảng 13 (khoảng vắt qua chân trời) | cột `case_certain`, `control_certain`, `ambiguous`, `censored_early` trong `main_metrics.csv`, `test_metrics.csv` |
| Bảng 14–15 (kịch bản S6) | dòng `[imp_L]`, `[imp_mid]`, `[imp_R]`, `[imp_M3]`, `[draws]` trong `main_deltas.csv`, `test_deltas.csv` |
| Bảng 16 (biến thiên giữa các lần rút) | `runs/cv/label_draws_spread.csv`, `runs/test_label_draws_spread.csv` |
| Bảng 17 (S11, số mốc thay đổi) | `runs/supplementary/s11_audit.json` |
| Bảng 18 (S11, M3 − M2) | `runs/cv/S11_deltas.csv`, `runs/supplementary/s11_test_deltas.csv` |
| Bảng 19–20 (nhóm giữ, nhóm bị loại) | `runs/supplementary/population.json` |
| Bảng 21 (slope theo cách tính) | `runs/supplementary/calibration_slopes.csv` |
| Bảng 22 (slope tái hiệu chuẩn) | `runs/supplementary/recalibration.json` |
| Hình 21, độ nhạy | `runs/sensitivity_summary.csv` |

Quy ước cột: `d_auc`, `auc_lo`, `auc_hi` là ΔAUC và KTC 95%; `d_nb_core`, `nb_lo`, `nb_hi` là ΔNB_core; `d_ipa`,
`ipa_lo`, `ipa_hi` là ΔIPA; `conclusion` là nhánh theo quy tắc khóa trước (`Added value`, `Equivalent`,
`Inconclusive`); `h` là chân trời tính bằng ngày.

---

## 8. Chạy ứng dụng Streamlit

```powershell
python -m streamlit run app.py
```

Mở trình duyệt tại địa chỉ in ra (mặc định http://localhost:8501). Năm trang:

1. **Patient risk** – nguy cơ 1, 2, 3 năm kèm khoảng 95%, vùng nguy cơ, yếu tố đẩy nguy cơ, so sánh bốn mô hình.
   Mô hình mặc định là mô hình **được khuyến nghị**: mô hình đầy đủ nhất mà dữ liệu cho phép, trừ khi đó là M3 thì
   dùng M2 (vì tốc độ teo từ MRI lặp không thêm giá trị tiên lượng). Có thể chọn M3 trong ô “Model”.
2. **Add patient** – nhập một lượt khám (thang đo, MRI, lịch sử). Dữ liệu vi phạm ràng buộc huấn luyện bị từ chối kèm lý do.
3. **Patient list** – tìm kiếm, gắn sao, xóa; nhập tệp ZIP xuất từ ADNI (lấy lượt MCI mới nhất của mỗi người, bỏ qua
   người thuộc tập huấn luyện).
4. **Model performance** – AUC, hiệu chuẩn, đường quyết định, ma trận nhầm lẫn, kết luận về MRI lặp.
5. **Study cohort** – dữ liệu huấn luyện ADNI 80% (cần `runs/train_inputs.csv` từ `train.py`) và nhóm bệnh nhân của bác sĩ.

Hồ sơ bệnh nhân lưu tại `system/instance/profiles.sqlite` (đổi bằng biến môi trường `MCI_RISK_DB`). Ứng dụng không có
đăng nhập: chỉ chạy trên máy tin cậy, không nhập họ tên thật của người bệnh. Dừng ứng dụng: `Ctrl + C`.

---

## 9. Chạy ứng dụng web (FastAPI + Next.js)

Cần hai cửa sổ terminal. Backend và Streamlit dùng chung kho bệnh nhân và mô hình, nên cho kết quả giống hệt nhau.

### 9.1. Backend (terminal 1)

```powershell
cd C:\ALZ\Alzheimer\web
..\system\.venv\Scripts\python.exe -m uvicorn backend.api:app --reload --port 8000
```

```bash
cd ~/ALZ/Alzheimer/web
../system/.venv/bin/python -m uvicorn backend.api:app --reload --port 8000
```

Kiểm tra: mở http://127.0.0.1:8000/api/health (phải trả về trạng thái ok) và http://127.0.0.1:8000/docs (tài liệu API).

### 9.2. Giao diện (terminal 2)

```powershell
cd C:\ALZ\Alzheimer\web
pnpm install
pnpm dev
```

Mở http://localhost:3000. Giao diện mặc định gọi backend tại `http://127.0.0.1:8000`; muốn đổi, tạo tệp
`web/.env.local` với dòng `NEXT_PUBLIC_API_URL=http://<địa-chỉ>:8000` rồi chạy lại `pnpm dev`.

Bản chạy thật (nhanh hơn `pnpm dev`):

```powershell
pnpm build
pnpm start          # http://localhost:3000
```

Kiểm tra kiểu TypeScript: `pnpm typecheck`.

### 9.3. Biến môi trường của backend

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `MCI_RISK_SYSTEM_DIR` | `../system` | thư mục chứa `mci_risk/` và `runs/` |
| `MCI_API_DB` | `system/instance/profiles.sqlite` | kho bệnh nhân và phản hồi của bác sĩ |
| `CORS_ORIGINS` | – | thêm địa chỉ frontend được phép (localhost:3000/3001 luôn được phép) |

### 9.4. Cho máy khác trong mạng nội bộ truy cập

```powershell
..\system\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

Đặt `NEXT_PUBLIC_API_URL=http://<IP-máy-chủ>:8000` trong `web/.env.local`, đặt `CORS_ORIGINS=http://<IP-máy-chủ>:3000`,
chạy `pnpm build` rồi `pnpm start -H 0.0.0.0`. Mở cổng 3000 và 8000 trên tường lửa. Hệ thống không có đăng nhập, chỉ
dùng trong mạng tin cậy.

---

## 10. Đóng gói bản phát hành không kèm dữ liệu

```powershell
python make_release.py
```

Tạo `dist/MCI_Dementia_Risk.zip`: mã nguồn, giao thức, mô hình, kết quả tổng hợp (kể cả `runs/supplementary/`), không có
`data/train`, `data/test` hay tệp ở mức người tham gia. Chương trình quét tiêu đề mọi CSV và khóa mọi JSON, và từ chối
tạo gói nếu còn cột định danh (RID, PTID, IMAGEUID…). **Chỉ gói này** được chia sẻ ra ngoài nhóm nghiên cứu.

---

## 11. Xử lý lỗi thường gặp

| Hiện tượng | Nguyên nhân và cách sửa |
| --- | --- |
| `py : The term 'py' is not recognized` | Cài lại Python 3.10 từ python.org, tích “py launcher”; hoặc dùng đường dẫn đầy đủ tới `python.exe` |
| `... cannot be loaded because running scripts is disabled` khi activate | Không activate, gọi thẳng `.\.venv\Scripts\python.exe`; hoặc `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: No module named 'mci_risk'` | Chạy lệnh trong thư mục `system` (hoặc `web` cho backend) |
| `pip` báo không tìm thấy bản phù hợp của pandas/numpy | Đang dùng Python quá cũ (< 3.10); tạo lại `.venv` bằng `py -3.10` |
| `FileExistsError: data\train already exists and is not empty` | Xóa `data/train` và `data/test` rồi chạy lại `split_dataset.py` |
| `Expected exactly one DXSUM.csv, found 0` | Sai đường dẫn dữ liệu, hoặc chưa chạy Bước 4 |
| `Expected exactly one DXSUM.csv, found 2` | Thư mục dữ liệu có hai bản của cùng một bảng; giữ lại một |
| `participants appear in both training and test data; evaluation stopped` | Đưa nhầm thư mục train vào `evaluate.py`, hoặc chia dữ liệu không bằng `split_dataset.py` |
| `runs/cv/main_oof.csv.gz is missing` khi chạy `supplementary.py` | Chạy `python validation.py --only main` trước |
| `MemoryError` hoặc máy treo khi chạy `validation.py` | Chạy với `--workers 1`, hoặc tách `--only main` rồi `--only S11 ...` |
| Web báo “Cannot reach the backend API” | Backend chưa chạy hoặc sai cổng; mở http://127.0.0.1:8000/api/health để kiểm tra; kiểm tra `NEXT_PUBLIC_API_URL` |
| `Port 8000 is already in use` / `8501` / `3000` | Đổi cổng: `--port 8001` (nhớ đổi `NEXT_PUBLIC_API_URL`), `streamlit run app.py --server.port 8502`, `pnpm dev -p 3001` |
| Trang Study cohort không hiện phần ADNI | Thiếu `runs/train_inputs.csv`: chạy `python train.py` hoặc `python train.py --inputs-only` |
| Không có khoảng 95% trên thẻ nguy cơ | Thiếu `runs/bootstrap_*.json`: chạy `python uncertainty.py` |
| Lỗi đường dẫn quá dài trên Windows | Đặt dự án ở thư mục ngắn như `C:\ALZ` |

---

## 12. Ghi chú về tái lập và dữ liệu

- **Hạt giống ngẫu nhiên** cố định: chia fold 42 + r; chấm điểm 1042 + r; vòng trong 10r + f; chọn λ cuối 2026;
  bootstrap chênh lệch 7; rút nhãn bổ sung: luồng riêng [r, f, 99] (CV) và 77 (test), bootstrap 5; đánh giá test 2026;
  bootstrap cá nhân 42. Chạy lại trong cùng môi trường cho đúng cùng kết quả.
- **Khác phiên bản thư viện** (numpy, scipy) có thể làm các tệp mô hình khác ở chữ số thập phân cuối (cỡ 10⁻¹⁵); các
  con số làm tròn trong báo cáo không đổi.
- Các phân tích ở `supplementary.py`, S11 và 20/50 lần rút nhãn là **thăm dò**, được thêm sau khi đã xem kết quả, và
  được ghi trong mục `amendments` của `config/protocol.json`. Quy tắc quyết định và phân tích chính không đổi.
- Kết luận về tốc độ teo chỉ áp dụng cho lượt tái khám đã có MRI lặp (xem Mục 7.11 của báo cáo).
- Ứng dụng là công cụ hỗ trợ nghiên cứu, chưa được kiểm chứng ngoài và chưa hiệu chuẩn cho cơ sở khác; ngưỡng 15% và
  30% chỉ là ngưỡng minh họa. Không dùng cho người đang điều trị kháng thể kháng amyloid.
