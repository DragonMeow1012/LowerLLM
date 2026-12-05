# `Gemma-4-26B-A4B` 低顯存多模態部署教學（`2.9G ~ 3.9G VRAM`）

若需要單檔不分片、Apache-2.0 授權且支援 `40K` 長上下文的模型，可使用 `examples/gemma4_26b/` 部署 `unsloth/gemma-4-26B-A4B-it-GGUF`（`UD-Q3_K_M` + `mmproj-F16`）。

---

## 一、配置檔位與實測表現

- **下載檔案**：`gemma-4-26B-A4B-it-UD-Q3_K_M.gguf`（`11.85 GiB`）＋ `mmproj-F16.gguf`（`1.11 GiB`，省下 `1.02 GiB` RAM）
- **架構特性**：30 層中僅第 **`5, 11, 17, 23, 29`** 層為全局注意力（Global Attention），其餘 25 層為視窗 `1024` 的滑動視窗注意力（SWA），長視窗顯存開銷極低。

| 配置模式 | 啟動參數 | 實測顯存峰值 (`VRAM`) | 實測記憶體 (`Working Set`) | 長文預填 (`Prefill`) | 回答吐字 (`Decode`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **黃金配置 (`4g_15g`)** | `--profile 4g_15g` (`40K` ctx, `ub=2048`) | **`3.49 ~ 3.97 GiB`** | **`14.0 ~ 14.4 GiB`** | **`1,080 ~ 1,442.7 tok/s`** | **`26 ~ 40 tok/s`** |
| **極限配置 (`3g_8g`)** | `--profile 3g_8g` (`12K` ctx, `ub=512`, 退 8 層 SWA) | **`2.60 ~ 2.92 GiB`** | **`9.0 ~ 11.1 GiB`** | **`454 ~ 506 tok/s`** | **`18 ~ 35 tok/s`** |

---

## 二、快速安裝與啟動

```bash
# 1. 安裝依賴
pip install -r requirements.txt

# 2. 下載主模型與 mmproj-F16 (合計 12.96 GiB)
python examples/gemma4_26b/download_gemma4.py --models-dir ./models/gemma4_26b

# 3. 啟動伺服器（需 llama-server >= b10800 置於 ./bin/ 或 PATH）
python examples/gemma4_26b/start_gemma4_server.py --profile 4g_15g --port 8081

# 4. 測試推論速度與圖片辨識
python examples/quick_test.py --port 8081
```
