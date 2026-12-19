# 検証の補助スキル（外部から取り込んだもの）

2026-12-19 にユーザーの指示で取り込んだ。取り込み時にスクリプトを読み、通信・シェル実行・発注をしないことを確認している（例外は下の「使わないもの」）。

| スキル | 出どころ | 使う場面 |
|---|---|---|
| market-data-hygiene | aperiodic-io/quant-skills（Foundations）commit c77ce58 | T2: 足データの欠落・重複・時刻・OHLC整合の点検 |
| lookahead-audit | 同上 | T3〜T6: 指標・フィルター・シグナルの先読み点検 |
| backtest-audit | 同上 | T4〜T7: 約定タイミングとコスト計上の監査 |
| audit-search | javadzareei/overfit-audit 0.4.0（commit 5e0f6fb） | T7: Deflated Sharpe、PBO、Reality Check、SPA |
| check-lookahead | 同上 | T3〜T6: シグナル関数の打ち切りテスト |
| trade-null | 同上 | T7: 同じ形のランダム売買との比較 |

`audit-search` などが使う Python ライブラリ `overfit-audit==0.4.0` は requirements.txt に入っている（PyPIの配布物がリポジトリのソースと一致することを確認済み）。

## 守ること
- これらは補助資料を出すだけ。合格基準（docs/spec_common.md 5章）と判定は変えない。結果は参考としてレポートに添える。
- 使わないもの: `--source aperiodic`、`--demo`（外部サービス Aperiodic からデータを取得する）。価格データは fx-strategy-data の mt5/ だけを使う。
- 暗号資産向けの項目（資金調達率、強制ロスカット、24時間365日の暦）はFXに当てはまらない。たとえば `check_data.py` の gaps は週末を欠落として数えるので、週末と祝日を除いて読む。
- 約定の規約は CLAUDE.md が正（確定足で判定、次足始値で約定、同じ足では損切り優先）。スキルの既定と違う場合は CLAUDE.md に合わせる。
- 更新するときは、差分を読んでから commit を書き換える。

ライセンスはどちらも MIT（`_licenses/`）。
