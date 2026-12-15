# 使い方の紹介動画（約1分30秒）の録画と組み立て

参考動画（ホテル_メニュー開発.mp4）と同じ作りで、アプリの使い方だけを見せる紹介動画を作る。

構成: タイトル → ① 投稿する（スマホ・熟練者）→ ② 見て学ぶ（スマホ・若手）→ ③ 探す（スマホ・若手）
→ ③の補足 タグは管理者が整える（PC・短め）→ ③ 言葉で探す（スマホ・若手）→ タイトル

| ファイル | 内容 |
| --- | --- |
| `record_screens.py` | アプリをこの場で起動し、ブラウザで使い方どおりに操作して録画する（スマホ 390x844、PC 1200x675） |
| `overlay.js` | 録画中だけ重ねる表示。指の丸（スマホ）・マウスの矢印（PC）・タップの波紋・注目箇所の枠 |
| `compose_promo.py` | スマホの枠・PCのカード・説明文・早送りの札を付けて組み立てる |
| `telops.csv` | 説明文の文言（id・段階の札・役割・説明文）。表示する時刻は録画のときに記録される |

## 録画の決まり
- スマホで使う場面はスマホの大きさで録画して、スマホの枠に入れて見せる
- 説明文（テロップ）は録画に焼き込まず、後から合成する
- 指の位置・マウスの矢印と、タップ・クリックした所が分かるようにする
- 注目してほしいところは枠で囲む
- 文字の入力は1文字ずつゆっくり見せる
- AIの処理を待つところは早送りし、「▶▶ 早送り ×N」の札を出す

## 作り方

```bash
pip install -r requirements-dev.txt playwright pillow httpx
# 日本語の太字フォント（Noto Sans CJK JP）が必要: apt-get install fonts-noto-cjk
python promo/record_screens.py --video 作業動画.mp4 --out promo_out/rec
python promo/compose_promo.py --rec promo_out/rec --out promo_out/final
```

出力（`promo_out/final`）: `promo.mp4`（説明文あり）、`promo_clean.mp4`（説明文・早送りの札なし）

説明文の文言を直すときは `telops.csv` の text 列を書き換えて、合成だけやり直す（録画し直しは不要）:

```bash
python promo/compose_promo.py --rec promo_out/rec --out promo_out/final --telops-only
```

改行の位置を決めたいときは、文言の中に `\n` と書く（何も書かなければ「、」「。」の後ろで自動で改行する）。

## 注意
- 音声認識（Whisper）とLLMは録画の場では呼ばない。文字起こし・手順書の文面は Colab で実際に動かしたときの結果、
  タグの元になる言葉と作業の種類の選択はデモ用に用意したもの。タグ一覧はセルの初期データをそのまま使う。
  動画の変換・字幕・手順書PDF・タグの照合・検索などはアプリ本体がそのまま動く
- 手順書PDFの場面は、スマホでPDFを開いたときの見た目を、実際に作られたPDFを画像にして再現している
- Chromium は環境にあるものを使う（`--chromium` または環境変数 `PROMO_CHROMIUM` で指定できる）
