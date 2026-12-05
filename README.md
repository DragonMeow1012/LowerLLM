# LowerLLM — 如何在 `1.8G ~ 4.0G` 低顯存下流暢運行大語言／多模態模型

聚焦於 **`1.8 GiB ~ 4.0 GiB` 低顯存（VRAM）** 環境，不需修改 `llama.cpp` 原始碼、不需重訓模型，透過 **GGUF 二進位張量拆解與三級記憶分流（VRAM + RAM + NVMe SSD）調校配方**，在消費級顯卡或筆電上流暢運行 **`Qwen4-35B-A3B`（總參數 `55.5B`）** 與 **`Gemma-4-26B-A4B`** 等原生多模態模型。

---

## 一、核心調校原理（`1.8G ~ 4.0G` 顯存不卡頓的關鍵）

完整原理解析與避坑細節見 **[docs/PRINCIPLES_AND_TUNING_ZH.md](docs/PRINCIPLES_AND_TUNING_ZH.md)**：

1. **三級儲存精準分工**：
   - **GPU 顯存 (`1.8 ~ 3.7 GiB`)**：只留每字 100% 必算的輕量注意力主幹（僅 `1.36 ~ 1.91 GiB`）與獨立輸出分類頭 `output.weight`（`~0.38 GiB`）。
   - **系統記憶體 RAM (`11 ~ 17 GiB`)**：以 `--cpu-moe` 存放稀疏路由專家（每字僅喚醒 `~3B–4B` 參數），並以 `--no-mmproj-offload` 讓 `mmproj-F16` 視覺投影器在純文字時佔用 **`0 MB` 顯存**。
   - **NVMe SSD (`10.73 GiB` 零記憶體區)**：以 `--load-mode mmap --lazy-mode on` 將 `Qwen4` 的 `20.48B` 靜態詞組表（`per_layer_token_embd.weight`）留在 SSD 按需讀取（每字僅讀 `~0.2 MiB`）。
2. **四條必設黃金規則**：
   - **無痛退讓純查表與閒置層**：`-ot "(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"` 立省 `~730 MiB` 顯存且 **0% 掉速**。
   - **退層時嚴格保護全局／稀疏注意力層**：保留 Qwen4 的第 `3,7,11,15,19,23,27,31,35,39` 層與 Gemma-4 的第 `5,11,17,23,29` 層在 GPU；且筆電上不宜退超過 6~8 層主幹以免擠爆雙通道 RAM 頻寬。
   - **保留 GPU `op_offload` 並放大 `--ubatch-size` (`1024~2048`)**：減少 4 倍重複 PCIe 專家搬運，長文預填可突破 **`1,200+ tok/s`**。
   - **使用對稱 KV 快取型別**：固定設 `-ctk q8_0 -ctv q8_0` 或 `-ctk q4_0 -ctv q4_0`，避開 `-ctk q8_0 -ctv q4_0` 缺少預編譯核心而退回 `F16` 慢速重算的隱藏坑。

---

## 二、測試硬體平台對照

| 項目 | 🖥️ **平台 A：桌機測試機（已完成實測）** | 💻 **平台 B：筆電測試機（待補測對照）** |
| :--- | :--- | :--- |
| **CPU** | Intel Core i7-14700KF（20C / 28T） | *(待補測)* |
| **系統記憶體 (RAM)** | 32 GB DDR5-5600（雙通道） | *(待補測)* |
| **GPU 與匯流排** | RTX 4080 SUPER（PCIe 4.0 x16，以硬體氣球鎖死顯存上限 `1.85G ~ 4.05G`） | RTX 4060 8GB（，PCIe 4.0 x8） |
| **SSD** | Crucial P3 Plus 1TB PCIe 4.0 NVMe SSD | *(待補測)* |
| **推論引擎** | `llama.cpp b12977` (CUDA 13.5) | `llama.cpp b12977+` (CUDA 12.4 / 13.5) |

---

## 三、平台 A（本機桌機）各檔位實測數值總表

### 1. `Qwen4-35B-A3B`（總參數 `55.5B` = `35B` MoE + `20.48B` SSD Engram）

| 檔位名稱 | 量化 / 視窗 | 關鍵參數 (`-b` / `-ub` / `-ot`) | 閒置顯存 | **峰值顯存 (`VRAM`)** | **RAM Working Set** *(Commit)* | **6.7K 長文讀取 (`Prefill`)** | **長文吐字 (`Decode`)** | **程式吐字 (`Decode`)** | **1080p 讀圖 (`TTFT`)** | **8 位數算數** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **🧊 1. 探底檔** | `UD-IQ2_XXS` / `16K` | `1024/512`，退詞表+`40`+**20 層線性層** | `1,772 MiB` | **`1,853 MiB` (`1.81 GiB`)** | `11.62 GiB` *(4.10G)* | **`511.6 tok/s`** (`13.20s`) | **`19.1 tok/s`** | `17.2 tok/s` | — | ✅ |
| **🔥 1A. 極限省顯存檔** | `UD-IQ2_XXS` / `16K` | `1024/512`，**40 層主幹全留 GPU** | `~1,650 MiB` | **`~1,812 MiB` (`1.77 GiB`)** | `11.27 GiB` *(5.78G)* | `261.8 tok/s` *(8K)* | **`27.1 ~ 36.2 tok/s`** | — | **`3.88s`** *(熱態)* | — |
| **⚡ 2. 極限全速檔** | `UD-IQ2_XXS` / `16K` | `4096/2048`，**40 層主幹全留 GPU** | `2,837 MiB` | **`3,055 MiB` (`2.98 GiB`)** | `11.72 GiB` *(5.36G)* | **`1,207.8 tok/s`** (**`5.63s`!**) | **`35.9 tok/s`** | **`33.2 tok/s`** | **`~3.8s`** *(熱態)* | ❌ *(微偏)* |
| **🧪 3. 極限檔 + `MTP`** | `UD-IQ2_XXS` / `16K` | `2048/1024` + `draft-mtp` *(對照組)* | `2,995 MiB` | **`3,245 MiB` (`3.17 GiB`)** | `12.37 GiB` *(6.30G)* | `832.1 tok/s` (`8.13s`) | `34.8 tok/s` | `35.3 tok/s` | — | ❌ *(微偏)* |
| **🏆 4. 黃金甜點檔** | `UD-Q3_K_XL` / **`32K`** | `4096/2048`，退詞表+第 `0, 2, 40` 層 | `3,578 MiB` | **`3,738 MiB` (`3.65 GiB`)** | `15.24 GiB` *(6.12G)* | **`526.7 tok/s`** (`12.83s`) | **`29.2 tok/s`** | **`25.1 tok/s`** | **`5.51s`** *(熱態)* | ✅ **精確** |

### 2. `Gemma-4-26B-A4B`（總參數 `26B`，每字啟用 `3.8B`）

| 檔位名稱 | 量化 / 視窗 | 關鍵參數 (`-b` / `-ub` / `-ot`) | **峰值顯存 (`VRAM`)** | **RAM Working Set** *(Commit)* | **長文讀取 (`Prefill`)** | **回答吐字 (`Decode`)** | **2K 讀圖 (`TTFT`)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **🔥 極限檔 (`3g_8g`)** | `UD-Q3_K_M` / `12K` | `1024/512`，退 8 層 SWA 主幹 | **`2.60 ~ 2.92 GiB`** | `9.0 ~ 11.09 GiB` *(5.47G)* | **`454.4 ~ 506.0 tok/s`** | **`18.3 ~ 23.7 tok/s`** | **`3.77 ~ 5.29s`** |
| **🏆 黃金檔 (`4g_15g`)** | `UD-Q3_K_M` / **`40K`** | `4096/2048`，僅退第 `0, 1` 層 SWA | **`3.49 ~ 3.97 GiB`** | `14.02 ~ 14.43 GiB` *(7.25G)* | **`1,080.5 ~ 1,442.7 tok/s`** | **`25.9 ~ 40.0 tok/s`** | **`~3.3 ~ 4.5s`** |

---

## 四、平台 B（筆電端）同檔位實測對照表 *(預留待補測)*

在另一台筆電下載完任一檔模型後，直接執行 **`python benchmarks/run_lowvram_bench.py`**，腳本會自動偵測已下載的模型跑完測試，並在終端機印出可直接貼入下表的 Markdown 表格列（更多對照細節見 **[docs/BENCHMARKS_ZH.md](docs/BENCHMARKS_ZH.md)**）：

| 測試檔位 (`Qwen4-35B-A3B`) | 閒置顯存 | **峰值顯存 (`VRAM`)** | **RAM Working Set** | **6.7K 長文讀取 (`Prefill` / `TTFT`)** | **長文吐字 (`Decode`)** | **程式吐字 (`Decode`)** | **8 位數算數** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1_UltraFloor_IQ2 (退20層)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **1A_Extreme_IQ2_ub512 (省顯存)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **2_Extreme_IQ2_ub2048 (全速)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **3_GoldenLite_IQ3_ub1024** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **4_Golden_Q3_ub2048 (32K)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## 五、快速啟動與壓測指令

```bash
# 1. 安裝基本依賴
pip install -r requirements.txt

# 2. 下載最新支援 Qwen4 之 llama.cpp CUDA 執行檔 (--cuda 12.4 或 13.5 依 nvidia-smi 選擇)
python examples/qwen4_35b/upgrade_llama_cpp.py --cuda 12.4 --dest ./bin_qwen4

# 3. 下載模型雙分片與 mmproj-F16 (--quant 可選 UD-Q3_K_XL / UD-IQ3_XXS / UD-IQ2_XXS)
python examples/qwen4_35b/download_qwen4.py --quant UD-Q3_K_XL --models-dir ./models/qwen4_35b

# 4A. 日常啟動推論伺服器 (--profile golden_q3 / golden_iq3 / extreme_iq2_lowvram / extreme_iq2_fast)
python examples/qwen4_35b/start_qwen4_server.py --profile golden_q3 --port 8081

# 4B. 在新機器自動跑標準化壓測並輸出 Markdown 表格列
python benchmarks/run_lowvram_bench.py
```

* 詳細原理與調校配方：[docs/PRINCIPLES_AND_TUNING_ZH.md](docs/PRINCIPLES_AND_TUNING_ZH.md)
* 雙平台完整基準表：[docs/BENCHMARKS_ZH.md](docs/BENCHMARKS_ZH.md)
* 模型安裝指南：[docs/DEPLOY_QWEN4_35B_ZH.md](docs/DEPLOY_QWEN4_35B_ZH.md) ｜ [docs/DEPLOY_GEMMA4_26B_ZH.md](docs/DEPLOY_GEMMA4_26B_ZH.md)
