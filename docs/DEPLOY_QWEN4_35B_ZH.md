# `Qwen4-35B-A3B` 低顯存三級分流部署教學（`1.8G ~ 3.6G VRAM`）

本教學示範如何在消費級顯卡或筆電（如 `RTX 4060 Laptop 8GB`）上，使用標準 `llama.cpp`（`>= b12977`）部署 `unsloth/Qwen4-35B-A3B-GGUF`（`35B` MoE 主模型 ＋ `20.48B` Engram 記憶表 ＋ 原生視覺 `mmproj-F16`）。

---

## 一、依硬體配額選擇量化檔位

請先查看系統可用記憶體（RAM）、顯存餘裕（`nvidia-smi`）並確認模型存放於 **NVMe SSD** 內建硬碟（因為第 2 分片 `10.73 GiB` 的 Engram 表將透過 `--lazy-mode on` 直接留在 SSD 按需讀取）：

| 方案 | 推薦硬體條件 | 下載量化型號 | 主分片 (駐留 RAM) | 第 2 分片 (留 SSD) | 實測顯存峰值 (`VRAM`) | 實測速度表現 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **🏆 黃金檔 (`golden_q3`)** | 總 RAM `32 GB`（可用 `16~18G`）＋ 顯存 `~3.5G` | `UD-Q3_K_XL` | `18.03 GiB` | `10.73 GiB` | **`~3.35 ~ 3.65 GiB`** *(32K 上下文)* | 吐字 `25~29 tok/s`、長文與多步算數精準度滿分 |
| **⚖️ 輕量 3-bit 檔 (`golden_iq3`)** | 總 RAM `24~32 GB`（省 `2G` RAM）＋ 顯存 `~3.2G` | `UD-IQ3_XXS` | `16.03 GiB` | `10.73 GiB` | **`~3.1 ~ 3.4 GiB`** *(24K 上下文)* | 保留 3-bit 品質，更適合多程式共用環境 |
| **🔥 極限省顯存檔 (`extreme_iq2_lowvram`)** | 總 RAM `16~24 GB`（可用 `11~12G`）或顯存 `< 2G` | `UD-IQ2_XXS` | `11.06 GiB` | `10.73 GiB` | **僅 `1.77 GiB`** *(ub=512)* | **吐字高達 `27~36 tok/s`、看圖 `3.9s`** |

---

## 二、四步完成安裝與啟動

### 步驟 1：安裝依賴與取得最新 `llama-server`（需 `>= b12611`）
先執行 `nvidia-smi` 查看右上角支援的 `CUDA Version`（`12.x` 選 `12.4`；`13.x` 選 `13.5`）：

```bash
pip install -r requirements.txt

# Windows 自動下載對應 CUDA 預編譯包：
python examples/qwen4_35b/upgrade_llama_cpp.py --cuda 12.4 --dest ./bin_qwen4
```
*(若為 Linux 環境，請 `git clone https://github.com/ggml-org/llama.cpp` 並以 `-DGGML_CUDA=ON` 編譯最新 `llama-server`。)*

### 步驟 2：高速下載雙分片與 `mmproj-F16.gguf`
`00001-of-00002.gguf` 與 `00002-of-00002.gguf` 必須位於同一目錄下（下載腳本會自動清理 `.cache` 避免佔用雙倍硬碟空間）：

```bash
# 下載黃金檔 UD-Q3_K_XL（或改傳 --quant UD-IQ3_XXS / UD-IQ2_XXS）
python examples/qwen4_35b/download_qwen4.py --quant UD-Q3_K_XL --models-dir ./models/qwen4_35b
```

### 步驟 3：啟動推論服務（內建首次 `mmap` 自動預熱）
由於開啟了 `--lazy-mode on` 與 `mmap`，剛開機第 1 次推論需從 SSD 載入初始熱區頁面（約 `12~16 秒`，第 2 次起即永久進入秒回熱態）。`start_qwen4_server.py` 會在 `/health` 就緒後自動執行一次預熱：

```bash
# 黃金檔 (~3.5 GiB VRAM, 32K 上下文)
python examples/qwen4_35b/start_qwen4_server.py --profile golden_q3 --port 8081

# 極限超低顯存檔 (~1.77 GiB VRAM, 16K 上下文)
python examples/qwen4_35b/start_qwen4_server.py --profile extreme_iq2_lowvram --port 8081
```

### 步驟 4：驗證推論速度與視覺讀圖
```bash
python examples/quick_test.py --port 8081
```

---

## 三、原生 `llama-server` CLI 參數對照（供 Docker / systemd 直接掛載）

### 1. 黃金檔 `UD-Q3_K_XL`（`~3.5 GiB` VRAM）
```bash
./bin_qwen4/llama-server \
  --model ./models/qwen4_35b/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  --mmproj ./models/qwen4_35b/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 512 \
  --alias lowerllm-bot --host 127.0.0.1 --port 8081 \
  --ctx-size 32768 \
  --flash-attn on -ctk q8_0 -ctv q8_0 \
  --batch-size 2048 --ubatch-size 1024 \
  --threads 12 --threads-batch 16 --parallel 1 \
  -ngl 99 --cpu-moe \
  --load-mode mmap --lazy-mode on \
  -ot "(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|40)\..*)=CPU" \
  --fit off --cache-ram 2048 \
  --no-warmup --reasoning off --no-reasoning-preserve
```

### 2. 極限低顯存檔 `UD-IQ2_XXS`（`~1.77 GiB` VRAM）
```bash
./bin_qwen4/llama-server \
  --model ./models/qwen4_35b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --mmproj ./models/qwen4_35b/mmproj-F16.gguf --no-mmproj-offload --image-max-tokens 512 \
  --alias lowerllm-bot --host 127.0.0.1 --port 8081 \
  --ctx-size 16384 \
  --flash-attn on -ctk q4_0 -ctv q4_0 \
  --batch-size 1024 --ubatch-size 512 \
  --threads 12 --threads-batch 16 --parallel 1 \
  -ngl 99 --cpu-moe \
  --load-mode mmap --lazy-mode on \
  -ot "(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU" \
  --fit off --cache-ram 2048 \
  --no-warmup --reasoning off --no-reasoning-preserve
```
