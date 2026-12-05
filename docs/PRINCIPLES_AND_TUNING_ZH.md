# 低顯存流暢運作原理與 `llama.cpp` 精準調校配方

本文說明如何在**不修改 `llama.cpp` 原始碼、不重新訓練模型**的前提下，純靠理解模型二進位張量結構與硬體匯流排特性，將 `26B ~ 55.5B` 級別模型壓入 **`1.8 GiB ~ 3.9 GiB` 顯存** 並保持高速推論。

---

## 一、核心物理原理：把對的張量放在對的硬體層級

為什麼 `31B Dense`（稠密模型，`Q3_K_M` 約 `13.7 GiB`）在 `8GB` 顯卡上會掉到 `4.5 ~ 5.5 tok/s`，而檔案更大的 **`Qwen4-35B-A3B`（總檔 `21.8 ~ 28.8 GiB`，總參數 `55.5B`）** 卻能只用 **`1.77 ~ 3.65 GiB` 顯存** 跑到 **`25 ~ 36 tok/s`**？

關鍵在於**「每生成 1 個字實際需要搬運多少記憶體」**：
- **稠密模型（Dense）**：每吐 1 個字都必須把整顆模型權重 100% 讀過一遍。一旦溢出到雙通道系統 RAM（頻寬約 `60 ~ 80 GB/s`），讀取 `10+ GB` 權重直接把速度鎖死在 `~5 tok/s`。
- **新一代混合稀疏模型（Hybrid MoE + Engram）**：內部權重天然具備截然不同的存取頻率，完美對應電腦的三級儲存結構：

```mermaid
flowchart LR
    subgraph GPU["1. GPU 顯存 (1.8 ~ 3.6 GiB) — 高頻寬低延遲"]
        G1["非專家注意力主幹 (1.36 ~ 1.91 GiB)<br>+ 輸出分類頭 output.weight (0.35 ~ 0.40 GiB)<br>+ 稀疏 KV Cache & op_offload 計算緩衝"]
    end

    subgraph RAM["2. 系統記憶體 RAM (11 ~ 17 GiB) — 容量大"]
        R1["稀疏路由專家 routed_experts (9.1 ~ 15.5 GiB)<br>(--cpu-moe：每字僅啟用 ~3% 專家 ≈ 1.5~2.0 GB 讀取)<br>+ 視覺投影器 mmproj-F16 (--no-mmproj-offload 閒置 0 顯存)"]
    end

    subgraph SSD["3. NVMe SSD (10.73 GiB) — 零記憶體占用"]
        S1["20.48B Engram 靜態詞組表<br>per_layer_token_embd.weight<br>(--lazy-mode on：每字僅按需隨機讀取 ~0.2 MiB)"]
    end

    SSD -- "mmap 按需查表" --> RAM
    RAM -- "PCIe 批次/向量協同" --> GPU
```

---

## 二、GGUF 二進位張量拆解數據（實測依據）

使用 `benchmarks/inspect_qwen4_tensors.py` 直接拆解 `Qwen4-35B-A3B` 與 `Gemma-4-26B-A4B` 的 GGUF 標頭，可以看見為何主幹能輕鬆塞進小顯存：

### 1. `Qwen4-35B-A3B`（41 層：30 層 `Gated DeltaNet` 線性層 + 10 層 `QSA` 稀疏注意力 + 1 層 `MTP`）
- **`per_layer_token_embd.weight`（第 2 分片）**：`10,986.6 MiB`（`10.729 GiB`，`IQ4_NL`）— 純查表，留駐 NVMe SSD。
- **`routed_experts`（256 個專家）**：`UD-IQ2_XXS` 為 `9.094 GiB`；`UD-Q3_K_XL` 為 `15.453 GiB` — 留駐系統 RAM。
- **`non_expert_trunk`（全部 41 層非專家主幹）**：`UD-IQ2_XXS` 僅 **`1.361 GiB`**；`UD-Q3_K_XL` 僅 **`1.909 GiB`**！
- **`output.weight` vs `token_embd.weight`**：兩者獨立未共用（`output.weight` 約 `338~398 MiB`；`token_embd.weight` 為 `272.81 MiB`）。

### 2. `Gemma-4-26B-A4B`（30 層：25 層 `1024-SWA` 滑動視窗 + 5 層 `Global Attention`）
- **`routed_experts`（128 個專家）**：`UD-Q3_K_M` 為 `9.605 GiB` — 留駐系統 RAM。
- **`non_expert_trunk`（全部 30 層非專家主幹）**：僅 **`1.671 GiB`**！
- **共用詞表頭 `token_embd.weight`**：`0.564 GiB`（與輸出頭共用，合計常駐 GPU 核心僅 **`2.235 GiB`**）。

---

## 三、六大關鍵調校配方與踩坑排雷

### 配方 1：利用 `-ot` 無痛卸載「純查表張量」與「閒置草稿層」
- 在 `Qwen4-35B-A3B` 中，`token_embd.weight`（`273 MiB`）僅在進入第 0 層前做一次列索引查表，不含矩陣乘法；且輸出頭 `output.weight` 是獨立張量仍留在 GPU。
- 因此設定：
  ```bash
  -ot "(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"
  ```
  可直接省下 **`~730 MiB` 顯存（`273 MiB` 輸入詞表 + `~460 MiB` 第 40 層 MTP）且生成速度 0% 損失**！（注意：在 `Gemma-4` 等共用詞表模型上，切勿將 `output.weight` 退回 CPU，否則每字 `26 萬` 詞分類改由 CPU 計算會掉速）。

### 配方 2：顯存極度吃緊時，只退「線性層／滑動視窗層」，絕對保留全局注意力層！
- 若顯存連 `2.5 GiB` 都不到需要退讓部分主幹層，**千萬不可用 `-ngl` 從尾端盲砍**，應透過 `-ot` 只退讓固定小視窗層，避開負責長距離記憶的關鍵層：
  - **`Qwen4-35B-A3B` 必須留在 GPU 的 10 層 `QSA` 層號**：`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`（及含 PLE 投影的第 `1` 層）。可退讓 `0, 2, 4, 5, 6...` 等 `DeltaNet` 層。
  - **`Gemma-4-26B-A4B` 必須留在 GPU 的 5 層 `Global` 層號**：`5, 11, 17, 23, 29`。可退讓 `0, 1, 2, 3, 4, 6, 7, 8...` 等 `SWA` 層。
  - 同時留意：每多退一層主幹回 CPU，每字就多讀 `~45 MiB` 系統記憶體；在記憶體頻寬吃緊的筆電上不宜退超過 6~8 層，以免擠壓 MoE 專家頻寬。

### 配方 3：保留 GPU `op_offload` 並調大 `--ubatch-size`（長文讀取快 4 倍！）
- **切勿輕易加 `--no-op-offload`**：保留預設開啟的 GPU `op_offload` 僅多佔約 **`~350 MiB` 顯存緩衝**，但能讓長文預填借用 GPU Tensor Core 平行運算，實測比 `--no-op-offload` 快 **3.2 倍～4.4 倍**！
- **調大 `--batch-size 4096 --ubatch-size 2048`（顯存較緊時用 `2048 / 1024`）**：
  預設 `ubatch=512` 在讀取長文時，每 512 個字就要把全部十幾 GB 的 CPU 專家經由 PCIe 重複搬進顯卡一次；調大至 `2048` 直接減少 **4 倍 PCIe 重複傳輸**，長文預填可衝上 **`1,200 ~ 1,442 tok/s`**！

### 配方 4：避開「不對稱 KV 快取型別」導致的慢速 `F16` 退化坑
- **實測踩坑警報**：在官方預編譯的 `llama.cpp` CUDA 執行檔中，若設定不對稱的 `-ctk q8_0 -ctv q4_0`，啟動 Log 會跳出：
  `no FlashAttention vector kernel compiled for K/V types q8_0-q4_0, converting K and V to f16 instead (slow)`
  導致每吐 1 個字都把整個快取轉回 `F16` 慢速重算！
- **正確設法**：務必使用**對稱型別** —— **`-ctk q8_0 -ctv q8_0`** 或更省顯存的 **`-ctk q4_0 -ctv q4_0`**（兩者皆有原生編譯的 CUDA FlashAttention 核心）。

### 配方 5：視覺投影器採用 `mmproj-F16.gguf` ＋ `--no-mmproj-offload` ＋ 原圖無損 PNG
- 選用 **`mmproj-F16.gguf`（`0.84 ~ 1.11 GiB`）** 而非 `mmproj-F32.gguf`（`1.66 ~ 2.13 GiB`），精度完全無損且立省 **`~1 GiB` RAM**。
- 加上 `--no-mmproj-offload --image-max-tokens 512`：平時純文字對話時視覺編碼器佔用 **`0 MB` 顯存**，看 1080p/2K 截圖時僅需 `3.8 ~ 5.5 秒` 即可出字。傳入高解析截圖辨識小字數字時建議維持無損 PNG，避免低畫質 JPEG 色度壓縮模糊邊緣。

### 配方 6：在 `--cpu-moe` 低顯存模式下，關閉 `--moe-cache-mib` 與 `--spec-type draft-mtp`
- 未精調比例的 `--moe-cache-mib` 會在未命中時觸發每字同步 PCIe 複製，使速度跌至 `4 tok/s`。
- `Qwen4` 內建的 `draft-mtp` 雖有 `52%` 接受率，但在 `--cpu-moe` 下多字驗證會使每步隨機讀取的系統 RAM 專家數翻倍，實測與不開 MTP 速度打平卻多吃顯存與記憶體，關閉最為經濟。
