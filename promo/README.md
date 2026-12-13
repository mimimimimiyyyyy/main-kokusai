# 紹介動画（約2分。いまは1分54秒）の録画と組み立て

台本（10カット）に沿って、アプリの画面を録画し、紹介動画に組み立てる。

| ファイル | 内容 |
| --- | --- |
| `record_screens.py` | アプリをこの場で起動し、スマホの大きさ（390x844）のブラウザで台本どおりに操作して録画する（カット4〜8） |
| `overlay.js` | 録画中だけ重ねる表示。指の位置の丸・タップの波紋・注目箇所の枠（アプリ本体には入れない） |
| `compose_promo.py` | スマホの枠・作業映像・図を組み合わせて、テロップなしの動画を作り、最後にテロップを合成する |
| `telops.csv` | テロップの文言と表示時間（start・end は完成版の秒数、style は bottom=画面下 / title=画面中央） |

## 録画の決まり
- スマホで使う場面は、スマホの大きさで録画して、スマホの枠に入れて見せる
- テロップは録画に焼き込まず、後から合成する（`telops.csv`）
- 指の位置（丸）と、タップした所（波紋）が分かるようにする
- 注目してほしいところは枠で囲む
- 文字の入力は1文字ずつゆっくり見せる

## 作り方

```bash
pip install -r requirements-dev.txt playwright pillow httpx
# 1. 画面を録画する（作業動画はアプリに投稿する動画。カット1・2の映像にも使う）
python promo/record_screens.py --video 作業動画.mp4 --out promo_out/rec
# 2. 組み立てる
python promo/compose_promo.py --work-video 作業動画.mp4 --rec promo_out/rec --out promo_out/final
```

出力（`promo_out/final`）:
- `promo_telops.mp4` … テロップあり（完成版）
- `promo_clean.mp4` … テロップなし
- `clean/cut01.mp4`〜`cut10.mp4` … カットごと（テロップなし）

テロップの文言・時間を直すときは `telops.csv` を書き換えて、合成だけやり直す（録画し直しは不要）:

```bash
python promo/compose_promo.py --out promo_out/final --telops-only
```

## 注意
- 音声認識（Whisper）とLLMは録画の場では呼ばず、Colabで実際に動かしたときの結果
  （「このブレーカーの端子台に電線の結束してね」、手順「ブレーカー端子台への電線結束」など）を返す。
  動画の変換・字幕・手順書PDF・検索などはアプリ本体がそのまま動く
- カット7の手順書は、スマホでPDFを開いたときの見た目を、実際に作られたPDFを画像にして再現している
- Chromium は環境にあるものを使う（`--chromium` または環境変数 `PROMO_CHROMIUM` で指定できる）
