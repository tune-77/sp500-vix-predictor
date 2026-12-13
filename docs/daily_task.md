# 毎朝のS&P500予想タスク（Mac のClaudeで動かす）

日本時間 6:00 すぎ（米国市場が閉まった直後）に動かす。売買はしない。予想と答え合わせの記録だけ。

## 毎朝のタスクの指示文

```text
~/clawd/sp500-vix-predictor で、S&P500の予想と答え合わせをする。売買・注文・外への公開はしない。投資助言ではない。

1. 答え合わせ：`python3 -m daily.journal score` を実行。「終値を取れませんでした」と出たら、Webで前日と対象日のS&P500終値を調べて `--close YYYY-MM-DD=終値` で渡して再実行。
2. 読む：`python3 -m daily.journal context` で成績・直近の外れ・教訓を読む。
3. 調べる：インターネットからS&P500の情報（前日の値動き、先物、VIX、金利、今日の経済指標や決算の予定、大きなニュース）を集める。
4. 予想：今夜（米国の今日の取引日）のS&P500を予想する。教訓と直近の外れ方を必ず踏まえる。
5. 保存：次の形のJSONを `python3 -m daily.journal save` に標準入力で渡す。エラーが出たら直して保存し直す。
   {"target_date":"YYYY-MM-DD（米国の取引日）","direction":"up か down","prob_up":0〜1,"prev_close":前日終値,
    "pred_low":予想終値の下限,"pred_high":予想終値の上限,"confidence":"低/中/高","reasons":["根拠1","根拠2","根拠3"],
    "lessons_used":["使った教訓（なければ空）"]}
   米国が休場の日は保存しない。
6. 報告：日本語で短く。「昨日の答え合わせ（当たり/外れ、実際の値動き）」「今日の予想（向き・確率・幅・根拠3つ）」「成績（当たり率と、いつも上と言った場合との比較）」。
```

## 週1回（日曜）の振り返りの指示文

```text
~/clawd/sp500-vix-predictor で `python3 -m daily.journal context` と data/predictions.jsonl・data/results.jsonl の直近1週間を読み、外れた日の共通点を探す。
3つまでの短い教訓にして data/lessons.md に日付つきで追記する（古くて効いていない教訓は「見直し」と書き添える）。コードは変えない。最後に日本語で短く報告する。
```

## メモ
- データは data/（git に入れない）。消さないこと。
- 終値は Yahoo Finance から標準ライブラリで取る。Mac の python3 で証明書のエラーが出る時は certifi の入った Python で動かす。
