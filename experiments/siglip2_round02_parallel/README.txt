SigLIP2 Round 02 — Old-only vs Mixed 平行對照實驗
================================================

實驗目的
比較在保留第一輪資料與相同訓練資源下，加入新的煙霧候選資料是否帶來額外的學習效益。
Baseline 不更新；A Old-only 與 B Mixed 都獨立從 Round 1 best_model 開始，不互相接續。
舊資料、原始 checkpoint、先前 Round 2 結果不覆蓋。

Windows 解壓位置（請確保腳本直接位於該目錄）：
D:\workspace\siglip2_round02_parallel

資料來源
新增候選：D:\workspace\compare\different\prelabel\images（使用者提供 24,538 張）
原始資料：D:\workspace\CLIP_2class_dataset（train/val/test 各含 cloud 與 smoke）
初始權重：D:\workspace\siglip2_2class_finetuned\best_model
原始資料 cloud 對應 non_smoke。新資料只有在確認確實含煙、且未畫入框線或標籤後，
才能全部採 smoke 標籤。若 prelabel/images 中有無煙影像或畫上框線、文字等，
請先修正／改用同名的乾淨原圖。DINO 預標註結果不等於真實標籤。

1. 開 CMD，確認資料後執行（Python 標準函式庫即可）：
cd /d D:\workspace\siglip2_round02_parallel
python prepare_round02.py split --confirm-smoke-only-raw

切分 seed=42，固定 80/20，排除與舊資料跨 split 同名或 SHA256 相同及新資料內相同 SHA256。
複製資料，不動原始檔，輸出 hard_dataset/、hard_split_manifest.csv、
hard_split_summary.json、excluded.csv。若資料中有同一相機/事件連續影格，
即使 SHA256 不同也可能洩漏；這次先沿用隨機切分，正式研究需以場景/事件組別切分。
若舊資料 train/val/test 本身內容重複，會停止並提示。
若來源實際數目與 24,538 不同，警告並輸出實際數字；重複排除後實際樣本數可能較少。
未排除時：新 Train 19,630、Hard Val 4,908，Old/Mixed Train 1,075/20,705，
Old Val 230，Fixed Test 230。這些舊資料數量來自上一輪；實際以程式統計為準。
Hard Val 不參與任何一組的 checkpoint 選擇，也不參與訓練。

2. 開 Docker Desktop，CMD 執行：
docker compose -f docker-compose.train.yml build
docker compose -f docker-compose.train.yml run --rm -e CHECK_ONLY=1 siglip2-round02-parallel
docker compose -f docker-compose.train.yml run --rm siglip2-round02-parallel

也可使用附帶的 01_prepare.cmd、02_check.cmd、03_train.cmd。
檢查只讀模型與資料的 manifest 和 checksum，不執行 GPU 訓練。
如有重跑需求，改 RUN_NAME，例如：
docker compose -f docker-compose.train.yml run --rm -e RUN_NAME=round_02_parallel_retry siglip2-round02-parallel
已有結果與 split 保護，不自動刪除。若來源或標籤改變，使用新的專案資料夾重新切分。

公平對照設計
- A 與 B 都使用同一起始模型、prompts、最後兩層視覺 encoder 微調方式、seed、
  AdamW、learning rate=5e-6、batch_size=16、weight_decay=1e-4。
- 為排除類別比例混淆，每 batch 固定 8 smoke + 8 non_smoke。
  各類循環洗牌取樣，當類別耗盡才重洗；Old-only 的樣本會重複出現，
  Mixed 中舊、新煙霧同屬 smoke pool，non_smoke pool 與 A 相同。
  因為已平衡 batch，不另外做 class weighted loss。
- 默認 EPOCHS=3（每個 epoch 用同一固定步數），STEPS_PER_EPOCH=0 表示自動以
  Mixed 最大類別樣本數 / (batch_size/2) 向上取整，兩組每 epoch 都跑相同步數。
  若不排除任何圖片，約 2,524 steps/epoch、每組 7,572 updates。
  這是可配置的初步計算預算，不是已驗證的最佳設定。
  若使用較低的 STEPS_PER_EPOCH，部分 Mixed 影像可能未在第一輪被抽到。
- 共同使用原始 Old Val 的 balanced loss 選 best_model；不做 early stopping。
  額外報告兩組相同總步數最後一刻的 metrics，避免 best epoch 不同造成比較混淆。
  為節省磁碟，只保存 best_model，最後一步的權重不另外保存。
- Fixed Test、Hard Val、Old Val 三套資料採一致評估：
  其中 Hard Val 若全煙，Accuracy 等於 Recall，FPR、precision、F1 等為 null。
  Hard Val 與 Fixed Test 均不選模或調參；不可依據它們反覆調整訓練設定。
  本次資料是 image-level 分類與候選資料增益前導實驗，不等同正式 Level 5。
  新資料量、內容多樣性及採樣分布仍共同改變，不能將改進單獨歸因於 difficulty。
- 兩組為概念上的平行實驗，為節省 GPU 實際依序執行，權重不接續。

輸出：output/round_02_parallel/
  baseline/*_metrics.json
  old_only/best_model、mixed/best_model（各自最好的獨立權重）
  old_only/training_history.json、mixed/training_history.json
  old_only/training_summary.json、mixed/training_summary.json
  old_only/final_step_*_metrics.json、mixed/final_step_*_metrics.json
  metrics_comparison.csv（baseline、old_only、mixed 以及同更新步數 final_step）
  ROUND_COMPLETE.json、experiment_config.json、dataset_counts.json
不會指定 Mixed 為最終模型，也不會更新 Round 1 / 其他舊權重。

依賴及 GPU：沿用原 Dockerfile（PyTorch 2.11.0 CUDA 13.0、Transformers 4.53.3）。
本版本於開發環境完成語法、資料切分及取樣測試，尚未在使用者實際 GPU 上完整訓練。
