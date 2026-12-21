# 約定シミュレータとコストモデル（T4）

コードは `src/fxsys/backtest/simulator.py` と `costs.py`、テストは `tests/test_simulator.py`。数値は config/i01.yaml の `cost` と `pip_size`。

## 約定の決まり
| 場面 | 扱い |
|---|---|
| エントリー | 足 t の確定で出たシグナルを、次の足 t+1 の始値で約定。最後の足のシグナルは約定しない |
| 損切り・利確の値 | 約定値から sl_dist・tp_dist だけ離した値（戦略がATR×係数などで渡す）。tp_dist が無ければ利確なし |
| 損切り・利確の判定 | 約定した足を含め、各足の高値・安値で判定。同じ足で両方届いたら損切りを先とみなす |
| 窓を開けて始まった足 | 損切りを越えて始まったら始値で決済（損切りより不利）。利確を越えて始まったら利確の値で決済（有利な側に寄せない） |
| シグナルによる決済 | 足 t の確定で決めたら、足 t+1 の始値で決済。同じ足 t に反対方向のエントリーがあれば、同じ始値で持ち替える |
| 保有中のエントリーシグナル | 無視する（1ルール・1ペアで同時に1ポジション）。同時保有の上限はリスク管理（T7）で扱う |
| データの終わり | 残ったポジションは最後の足の終値で閉じ、exit_reason を end_of_data にする |

## コスト
- 損益(pips) = 値幅 − (スプレッド + スリッページ) + スワップ
- スプレッドは合格判定が3pips（`CostModel.from_config(cfg["cost"], "judge")`）、併記が2pips（`"ref"`）。1取引（往復）につき1回引く
- スリッページは1取引（往復）あたりの pips。今は 0（P1で実測に合わせて決める）
- スワップは、またいだサーバー日付の数 × 1日あたりの pips（受け取りが正）。金曜から月曜は3日分。今は買い・売りとも 0（未設定）
- 損切り・利確の判定は元データの価格（Bid）の足をそのまま使い、売りの決済でスプレッド分だけ早く届く効果は入れていない（スプレッドは損益から引くだけ）

## 出力（取引一覧）
side、signal_time、entry_time、entry_price、sl_price、tp_price、exit_time、exit_price、exit_reason（sl / tp / signal / end_of_data）、bars_held、nights、sl_pips、gross_pips、cost_pips、swap_pips、pnl_pips、r_multiple（損益÷損切り幅）、mfe_pips、mae_pips。

- MFE・MAE は約定値からの最大の含み益・含み損。損切り・利確で決済した足は、決済値までだけを数える
- ロット、金額の損益、ルールID・環境タグの付与は、リスク管理とレポート（T5〜T7）で足す

## 点検（T4時点）
- 先読みの静的スキャン（.claude/skills/lookahead-audit の scan_lookahead.py）: src/fxsys/backtest で指摘 0 件
- 打ち切りテスト: 実データ（USDJPY H1）にランダムなシグナルを入れ、データを途中で切っても、それまでに閉じた取引が1件も変わらないことをテストにした
- backtest-audit の損益の再計算は、戦略の結果が出るT5から使う（足ごとの目標ポジションが要るため）

## T5で足した決まり（2026-12-21）
- 時間切れ: シグナル表に max_bars 列があれば、約定した足を1本目として max_bars 本目の確定で決済を決め、次の足の始値で決済する（exit_reason は time）。損切り・利確が先に届けばそちらが優先
- 決済した足のシグナル: `simulate(..., entry_on_exit_bar=False)` にすると、損切り・利確で決済した足と、決済を決めた足のエントリーシグナルを捨てる（元の検証と同じ）。ルールの実行（`fxsys.strategies.runner`）は `config/i01.yaml` の `backtest.entry_on_exit_bar`（false）を使う。関数の既定は True（同じ始値で持ち替える）のまま

## 元の検証（engine.py）との違い
元のシミュレータと取引を1件ずつ比べた（docs/spec_rules.md、docs/reproduction_T5.md）。違いは、決済シグナルと時間切れの約定が、元は「その足の終値」、この実装は「次の足の始値」であることだけ。窓の扱いと損切り優先は同じ。元の検証はスワップとスリッページを入れていない。
