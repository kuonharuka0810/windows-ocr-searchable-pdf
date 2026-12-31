"""設定全部由環境變數讀入；預設值適用約 900 px 寬的書頁。"""
import os

TITLE = os.environ.get('OCR_TITLE', '')                      # 頁首固定印的書名；留空＝這本書沒有「書名＋頁碼」頁首
HEADER_Y1 = int(os.environ.get('OCR_HEADER_Y1', '40'))       # 頁首區下緣 y
PAGE_NO_X1 = int(os.environ.get('OCR_PAGE_NO_X1', '876'))    # 頁首頁碼右緣 x
BODY_X0 = tuple(int(x) for x in os.environ.get('OCR_BODY_X0', '61,81').split(','))  # 內文起點 x（可多個）
MODEL_URL = os.environ.get('OCR_MODEL_URL', '').rstrip('/')  # OpenAI 相容 API，例如 http://127.0.0.1:8080/v1；留空＝不用模型
MODEL = os.environ.get('OCR_MODEL', '')
