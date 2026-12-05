# LowerLLM — 極限低顯存流暢運行大語言／多模態模型調校指南

在僅有 **`1.8 GiB ~ 4.0 GiB` 可用顯存（VRAM）** 與 **`11 GiB ~ 18 GiB` 系統記憶體（RAM）** 的消費級顯卡或筆電（如 `RTX 4060 Laptop 8GB` 與其他程式共用顯存環境）上，透過 **`llama.cpp` 三級記憶分流（VRAM + RAM + NVMe SSD）精準調校配方**，流暢運行 **`Qwen4-35B-A3B`（總參數 `55.5B`）** 與 **`Gemma-4-26B-A4B`** 等原生多模態大模型。

實測最低僅需 **`1.77 GiB` 顯存** 即可達成 **`27 ~ 36 tok/s` 流暢生成**、**`500 ~ 1,200+ tok/s` 長文預填** 與 **1080p/2K 圖片精準辨識**。

---

## 🔍 原理定位：如何用原生 `llama.cpp` 達成極限低顯存流暢推論？

本儲存庫**不需魔改 `llama.cpp` 底層原始碼，亦無須重新訓練模型**，而是針對新一代混合稀疏架構拆解 GGUF 二進位張量結構，給出不掉速的精確分流配方與避坑參數（完整物理推導見 [docs/PRINCIPLES_AND_TUNING_ZH.md](docs/PRINCIPLES_AND_TUNING_ZH.md)）：

1. **善用模型與 `llama.cpp` 原生三級儲存機制**：
   - **GPU 顯存（`1.8 ~ 3.6 GiB`）**：僅常駐每字 100% 必算的輕量注意力主幹（`Gated DeltaNet` / `SWA` + 少數稀疏全局注意力層）與獨立輸出分類頭 `output.weight`。
   - **系統記憶體 RAM（`11 ~ 17 GiB`）**：透過 `--cpu-moe` 存放龐大的稀疏專家群（每字僅喚醒 `~3B–4B` 參數，完美契合雙通道 DDR4/DDR5 頻寬），並以 `--no-mmproj-offload` 讓視覺編碼器在閒置時佔用 **`0 MB` 顯存**。
   - **NVMe SSD（`10.73 GiB` 零記憶體區）**：針對 `Qwen4-35B-A3B` 內建的 `20.48B` 靜態詞組表（`per_layer_token_embd.weight`），透過 `--load-mode mmap --lazy-mode on` 直接留在 SSD 按需隨機讀取（每生成 1 字僅讀 `~0.2 MiB`），省下超過 `10 GiB` 記憶體。
2. **四大關鍵調校與避坑配方（實機壓測驗證）**：
   - **分離輸入詞表白省顯存**：將獨立的 `token_embd.weight`（`273 MiB`）與未使用的內建草稿層（`blk.40`）透過 `-ot` 退回 CPU，顯存立減數百 MB 且 **生成零掉速**。
   - **精準保護關鍵注意力層**：如需進一步壓縮顯存，僅退讓輕量線性／滑動視窗層，100% 避開全局／稀疏注意力層（如 Qwen4 的第 `3, 7, 11...` 層、Gemma-4 的第 `5, 11, 17, 23, 29` 層）。
   - **放大 `--ubatch-size` 消除 PCIe 重複搬運**：保留 GPU `op_offload` 並將 `ubatch` 設為 `1024 ~ 2048`，減少 4 倍專家跨匯流排重複搬運，長文讀取突破 **`1,200+ tok/s`**。
   - **避開不對稱 KV 快取核心退化坑**：官方預編譯 CUDA 執行檔缺乏 `-ctk q8_0 -ctv q4_0` 混搭核心，會每字退回 `F16` 慢速重算；務必採用對稱的 **`-ctk q8_0 -ctv q8_0`** 或 **`-ctk q4_0 -ctv q4_0`**。

---

## 📊 實機低顯存壓測基準總表

| 模型與配置檔位 | 總知識參數 / 每字啟用 | 實測顯存峰值 (`VRAM`) | 實測系統記憶體 (`Working Set`) | 6.8K 長文讀取 (`Prefill`) | 回答吐字 (`Decode`) | 適用硬體情境 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 🏆 **`Qwen4-35B-A3B` 黃金檔** *(`UD-Q3_K_XL`, 32K)* | **`55.5B`** *(35B+20.5B SSD)* / `3B` | **`3.35 ~ 3.65 GiB`** | **`15.2 ~ 16.9 GiB`** *(10.7G 留 SSD)* | **`527 ~ 1,100+ tok/s`** | **`25.1 ~ 29.2 tok/s`** | `6G~8G` 顯卡 ＋ `24G~32G` RAM（精準度滿分） |
| 🔥 **`Qwen4-35B-A3B` 極限檔** *(`UD-IQ2_XXS`, 16K)* | **`55.5B`** *(35B+20.5B SSD)* / `3B` | **`1.77 GiB`** *(ub=512)*<br>`2.98 GiB` *(ub=2048)* | **`11.3 ~ 11.7 GiB`** *(10.7G 留 SSD)* | **`1,207.8 tok/s`** *(ub=2048)* | **`27.1 ~ 36.2 tok/s`** | `< 2G~3G` 可用顯存 ＋ `16G~24G` RAM |
| 🧊 **`Qwen4-35B-A3B` 探底檔** *(`IQ2_XXS` 退 20 層)* | **`55.5B`** / `3B` | **`1.04 ~ 1.81 GiB`** | **`8.1 ~ 11.6 GiB`** | **`511.6 tok/s`** | **`17.2 ~ 19.1 tok/s`** | 顯存極度受限（`< 1.8G`）環境 |
| ⚡ **`Gemma-4-26B-A4B` 黃金檔** *(`UD-Q3_K_M`, 40K)* | `26B` / `3.8B` | **`3.49 ~ 3.97 GiB`** | **`14.0 ~ 14.4 GiB`** | **`1,080 ~ 1,442.7 tok/s`** | **`26.0 ~ 40.0 tok/s`** | 單檔不分片部署、`40K` 長視窗 |
| ❌ *對照：`31B / 27B Dense` 稠密模型* *(`Q3_K_M`)* | `27B ~ 31B` / **`100% 全開`** | `~6.5+ GiB` | `~9 ~ 11 GiB` | `120 ~ 180 tok/s` | `4.5 ~ 6.0 tok/s` | 溢出至系統 RAM 後受限記憶體頻寬嚴重卡頓 |

---

## 📂 目錄導覽

* **原理解析與調校配方**：[docs/PRINCIPLES_AND_TUNING_ZH.md](docs/PRINCIPLES_AND_TUNING_ZH.md)
* **`Qwen4-35B-A3B` 部署教學**：[docs/DEPLOY_QWEN4_35B_ZH.md](docs/DEPLOY_QWEN4_35B_ZH.md)
* **`Gemma-4-26B-A4B` 部署教學**：[docs/DEPLOY_GEMMA4_26B_ZH.md](docs/DEPLOY_GEMMA4_26B_ZH.md)
* **一鍵下載與啟動範例**：`examples/qwen4_35b/` 、 `examples/gemma4_26b/` 、 [examples/quick_test.py](examples/quick_test.py)
* **硬體氣球壓測治具與實測數據**：`benchmarks/`

---

## 🚀 三分鐘快速體驗（以 `Qwen4-35B-A3B` 為例）

```bash
# 1. 安裝基本 Python 套件
pip install -r requirements.txt

# 2. 自動下載支援 Qwen4 之最新 llama.cpp CUDA 版 (--cuda 12.4 或 13.5 依 nvidia-smi 顯示選擇)
python examples/qwen4_35b/upgrade_llama_cpp.py --cuda 12.4 --dest ./bin_qwen4

# 3. 高速下載模型雙分片與視覺投影器 (32G RAM 選 UD-Q3_K_XL；省顯存/16~24G RAM 選 UD-IQ2_XXS)
python examples/qwen4_35b/download_qwen4.py --quant UD-Q3_K_XL --models-dir ./models/qwen4_35b

# 4. 啟動低顯存推論伺服器 (若想壓到 ~1.8G 顯存改傳 --profile extreme_iq2_lowvram)
python examples/qwen4_35b/start_qwen4_server.py --profile golden_q3 --port 8081

# 5. 另開終端機測試生成速度與圖片文字辨識
python examples/quick_test.py --port 8081
```
