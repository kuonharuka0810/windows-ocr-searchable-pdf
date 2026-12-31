# windows-ocr-searchable-pdf

把繁體中文書頁圖片做成**可搜尋的 PDF**：用 Windows 內建的 OCR 讀字，用規則修正常見錯誤，再（選用）只把可疑的地方交給本機視覺模型確認。

> **English**: Turns page images of Traditional Chinese books into searchable PDFs. It uses the OCR engine built into Windows, fixes common mistakes with rules, and can optionally send only the doubtful spots to a local vision model. Everything runs on your own computer. Docs are in Traditional Chinese.

- 原圖無損保留，文字層是隱形的，搜尋時反白會落在正確的字上。
- 不用模型也能跑。模型只能在標記的位置補字或改字，不能改寫其他內容。
- 圖片不會離開你的電腦，除非你把模型網址設成外部服務。

## 需要什麼

- Windows 10 或 11，已安裝繁體中文（zh-Hant-TW）OCR 語言套件
- Python 3.11 以上
- 選用：`pdftotext`（Poppler 或 Xpdf），用來檢查 PDF 的文字讀不讀得回來
- 選用：支援圖片輸入、OpenAI 相容 API 的本機模型（例如 llama.cpp server）

## 使用

```powershell
pip install -r requirements.txt
python scripts\run.py 圖片資料夾 輸出資料夾
```

圖片依檔名中的數字排序，第 1 張就是第 1 頁。輸出：

| 檔案 | 內容 |
| --- | --- |
| `searchable.pdf` | 原圖加上隱形文字層 |
| `pages_text.jsonl` | 每頁一行的文字；`needs_review: true` 的行建議看原圖確認 |
| `P1/overlay_post.png` | 檢視圖：綠框正常、橘框可疑、洋紅框是 OCR 沒讀到的墨跡 |
| `pdf_verification.json` | PDF 讀回結果（有 `pdftotext` 才有） |

中斷後用同樣的指令再跑一次即可。改了規則或設定，請換新的輸出資料夾。

## 設定

用環境變數設定，例如 `$env:OCR_TITLE = '書名'`。

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `OCR_TITLE` | 空 | 每頁頁首固定印的書名。只適用「書名＋頁碼」的頁首，而且圖片順序要等於印刷頁碼；其他情況留空 |
| `OCR_HEADER_Y1` | `40` | 頁首區下緣的 y |
| `OCR_PAGE_NO_X1` | `876` | 頁首頁碼右緣的 x |
| `OCR_BODY_X0` | `61,81` | 內文每行起點的 x，可填多個 |
| `OCR_MODEL_URL` | 空 | 例如 `http://127.0.0.1:8080/v1`；空的就只用規則 |
| `OCR_MODEL` | 空 | 模型名稱 |
| `OCR_RULES_OFF` | 空 | 關閉指定規則，例如 `R1,R4` |

## 限制

- 規則是從**一本** 1,708 頁、橫排、頁寬約 900 px 的書歸納的。解析度差很多時，請先把圖片縮放到相近寬度，並用前 20 頁試跑。直排書沒有測過。
- 修正對照表（`postprocess.py` 開頭的 `R5_PAIRS` 到 `R7_PHRASES`）可能不適合你的書，請檢查後增減。
- 「，」和「、」互換這類錯誤抓不到，仍要人工校對。

規則內容和實測數據見 [docs/method.md](docs/method.md)。

## 測試

```powershell
python -m unittest discover -s tests -v
```

## 著作權提醒

請只處理你有權使用的書頁。圖片、OCR 文字和產生的 PDF 都含有書的內容，不要提交到公開 repo。

這是個人專案，不保證回覆問題。授權：[MIT](LICENSE)
