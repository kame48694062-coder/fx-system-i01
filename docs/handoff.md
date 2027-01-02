# 引き継ぎ（別プロジェクトで開発を続けるための手順）

2026-12-19、検討用プロジェクト「FX システム統括検討」で開発の進め方を決め、このリポジトリを作った。開発はユーザーの希望で別プロジェクトに分けて進める。新しいプロジェクトはこのリポジトリだけを見れば始められるように、必要なことをここに書く。

## 現在の状態
- T1（構成、CLAUDE.md、設定、pytest、CI）完了
- T2（足データの取り込み）完了
  - 4ペアのH1・H4・D1を data/processed/ にParquetで保存（2019-01-02〜2026-12-24。2026-12-26 に作り直した。元データの commit は data/processed/manifest.json）
  - 作り直し: `python -m fxsys.data.ingest --src ../fx-strategy-data/mt5`。読み込みは `fxsys.data.ingest.load_bars(symbol, timeframe)`
  - 欠落一覧: docs/data_gaps.md（data/processed/gaps.csv）。年末年始・クリスマスの休場のみ。要確認は 0 件（GBPUSD の末尾47本の欠けは、2026-12-26 の作り直しで解消）
  - time は足の始まり（UTC）。H4・D1はサーバー時間区切りで、n_h1 列に含まれるH1の本数が入る
- T3（指標と環境タグ）完了
  - 指標は `fxsys.features.indicators`、環境タグは `fxsys.features.env_tags.load_env_tags(symbol)`（H1の1本ごとに1行）。定義は docs/spec_env_tags.md
  - 環境タグは元の環境分析のコードと突き合わせ済み（2026-12-21。env_analysis.py と engine.py の全文は https://claude.ai/artifact/5UuDoYewiWW6TkAb8jb3gX ）: 4時間足はUTC 0・4・8…時区切り、日足はUTC22時区切り（どちらもH1から作る。T2の H4・D1 とは別）、EMA20・50・100・200、ATRは係数1/14の指数平均、250日中央値、時間帯は欧米重複がNY8〜12時。前回値幅の round3.py は未入手。残る違いは docs/spec_env_tags.md の「元コードとの突き合わせ」
  - T5で使う engine.py の決まり（EMAは最初の足から、ボリンジャーは標本標準偏差、コストは往復 USDJPY 1.6・EURJPY 2.0pips）も同じ節に書いた
- T4（約定シミュレータとコストモデル）完了
  - `fxsys.backtest.simulator.simulate(bars, signals, pip_size, cost)` が取引一覧を返す。シグナル表は `make_signals(index)` に entry（±1）・sl_dist・tp_dist・exit_long・exit_short を入れる。コストは `CostModel.from_config(cfg["cost"], "judge" または "ref")`
  - 約定とコストの決まりは docs/spec_backtest.md。スリッページとスワップは config で 0（未設定）のまま。値を入れるときはユーザーに確認する
- T5（6ルール＋比較用S12の実装と、既存PFの再現）完了（2026-12-21、PR #8）
  - 7ルールは元の検証コードの定義どおり（`src/fxsys/strategies/`、定義は docs/spec_rules.md）。元のコードは 2026-12-21 にユーザーが共有し、7組に使う部分を tests/original_engine.py に写してある。同じデータで動かすと、取引の回数・時刻・方向が元のコードと完全に一致する
  - `fxsys.strategies.runner.run_rule(rule_id, cfg, cost)` で取引一覧が出る。既存PFとの比較は docs/reproduction_T5.md（`python -m fxsys.reports.reproduce` で作り直す）。比較先は docs/reference_results.md と config/reference_i01.yaml
  - 既存PFと10%以内: 6組と7組の合計（検証 1.23→1.19）。S07 の検証だけ −11%（1.19→1.06）で、原因は元データの時刻修正（2026-12-15、fx-strategy-data e6c4d5a）。ユーザーが認めた（docs/decisions.md）。既存のフィルターありの値（1.50・1.96）も修正前のデータの値なので、T6でも同じ程度のずれが出うる。ずれたら、元のコードを今のデータで動かした値と比べて原因を分ける
  - S01 の tp_k は 3.0（2026-12-21 ユーザー決定。仕様書の 4.0 を訂正。docs/decisions.md）
  - T6で使う元のコード（round3.py の前回値幅・序盤、round3_wf.py の堅牢4＋序盤除外、env_analysis.py のタグ付け）の全文は、ユーザーが共有したファイルにある（プロジェクトの共有ファイル uploads/hearth/5d5211bb-ef42-4055-9fb5-8af4e25b5b1c）。T6の最初に docs/spec_env_tags.md の「残っている違い」と突き合わせる
- T6（環境フィルターと指標カレンダー停止）完了（2026-12-22、PR #9）
  - 既存PFと同じ条件での再現: 時間帯なし3条件は検証 1.50→1.39（−7.5%）。比較用の堅牢4＋序盤除外は 1.96→1.75、堅牢4条件は 1.76→1.58 で10%強低いが、原因はT5の S07 と同じ元データの時刻修正で、ユーザーが認めた（docs/decisions.md、docs/reproduction_T6.md）
  - フィルターの止め方は shadow（フィルターなしの取引から条件に当たるものを見送る。既存の検証と同じ。2026-12-22 ユーザー決定）。signal（条件に当たるシグナルを消す）は比較用に残してある。P2のライブでは、見送った取引も仮想ポジションとして追う実装が要る
  - 使い方: `run_rule(rule_id, cfg, cost, ctx, filter_set="no_session_3")`。取引一覧に、シグナルの足の環境タグと条件の真偽（env_ の列）が付く。条件と止め方は docs/spec_filters.md
  - 指標カレンダー: `python -m fxsys.data.calendar --src ../fx-strategy-data/mt5` で data/processed/calendar.parquet。calendar.csv の time 列は年間を通して UTC+2（サーバー時間ではない）。重要度が高で、ペアの2通貨の指標の30分前〜60分後は新規なし。元の検証の「近似の指標停止」はルールの定義として残し、カレンダーの停止を重ねている
  - 序盤（今回の進み）は、元の round3.py と同じく確定した日足の終値で測るように直した（docs/spec_env_tags.md）
  - 元の環境分析のコード（タグ付けと除外）は tests/original_env.py に写してある。修正前のデータ（fx-strategy-data 564dbfb）で動かすと、既存のフィルターありの値（1.50・318回、1.96・183回 など8条件）と完全に一致する
- T7（ウォークフォワード検証と年別レポート）完了（2026-12-22）
  - 結果は docs/report_T7.md（`python -m fxsys.reports.wf_report` で作り直す）、数え方は docs/spec_walkforward.md
  - 2026-12-22 ユーザー決定（docs/decisions.md）: ①PFは pips で数える ②最大DD15%以内は全期間で見て、1取引のリスクを 0.3% に下げる（config の risk.risk_per_trade） ③パラメータは固定が基本（変えるのはファンダメンタルの根拠が前もってある場合だけ） ④6組・時間帯なし3条件のまま、2項目の未達を認めて次へ進む。堅牢4＋序盤除外は比較用に並行して記録する
  - 基本の設定（6組、時間帯なし3条件、3pips、リスク0.3%）は、合格基準7項目のうち5項目を満たす: 検証期間のPF 1.45（pips）、取引 214回、最大DD 12.6%（全期間）、検証PF÷学習PF 1.29、Sharpe 0.83。未達は 検証期間の勝率 43.9%（基準45%）と、ウォークフォワードでPF1超の年の割合 60%（基準70%。2023年と2025年が1未満）。基準の値は変えていない
  - 口座のリスク管理は `fxsys.risk.portfolio.run_portfolio(trades, RiskLimits.from_config(cfg))`。同時ポジションの上限、日次・月次の停止、最大DDの全停止、金額の損益。見送った取引はルール側の動きを変えない（shadow と同じ）。最小ロットの丸めはP2で足す
  - ウォークフォワードは `fxsys.backtest.walkforward.walk_forward`。除外条件は元の検証（round3_wf.py）の相対PF規則で年ごとに決める
- T8（検証レポートの作成とスプレッドシートへの反映）完了（2026-12-23）。**P1（T1〜T8）はここまで。次はP2（デモ口座フォワード）で、タスク一覧はまだ無い**
  - 検証レポートは docs/report_I-01.md（`python -m fxsys.reports.validation_report` で作り直す）。T5〜T7の結果、ルール別の内訳、統合候補タブに入れた値をまとめた
  - 統合スプレッドシートは、ユーザーの了承（2026-12-23）を得て書き換えた: 統合候補タブ I-01 の行の 直近検証の勝率 48.1%→43.9%、直近検証のPF 1.50→1.45、数値の出所。更新ログに1行。採点の列（点数と総合点）は変えていない（検討用プロジェクトの定期レビューが管理）
  - P2はまだ始めていない。`src/fxsys/execution/` は空で、MT5につなぐ部分（確定足の取得、発注と照合、見送った取引の仮想ポジション、最小ロットの丸め、ライブ残高での停止、Discord通知、日次ログ、SPRT）は未実装。docs/spec_I-01.md 7章のタスク一覧はT8までなので、P2のタスク一覧（T9以降）をユーザーと決めてから進める。P2のタスク一覧（T9〜T17）と試運転までの計画は docs/spec_P2.md と docs/spec_I-01.md 8章（2026-12-23 ユーザー了承）。まず発注をしない空運転（段階A）、その後にデモ口座への発注（段階B）。デモ口座はユーザーが準備済み
  - T15（発注と照合）はMT5発注コードなので、AIはマージしない。PCでの作業（T10の読み取り確認、T14の起動、T15の発注確認）はユーザーの操作か了承が要る
- T9（ライブの仕様と設定）完了（2026-12-23）
  - 仕様は docs/spec_live.md。設定は config/i01.yaml の `live`、読み込みと点検は `fxsys.execution.settings.LiveSettings.from_config(cfg)`。モードは dry_run（空運転、今の値）と demo だけで、実口座の値や、切り上げ・デモ以外の口座を許す値は読み込みで止まる。リスクの値は config の `risk` をそのまま使う
  - 秘密は PC の `.env`（名前は .env.example）。`load_secrets(settings, env_file)` で読む。ライブの履歴は data/live/、ログは logs/live/（どちらもGit対象外）
  - 2026-12-23 ユーザー決定・回答（docs/decisions.md）: デモ口座はスタンダード口座・円建て・残高500万円にできた（リスク0.3%のまま発注）。PCは24時間つけておける。PC側の作業はできるだけ Claude Code で行う（承認済みフォルダ `D:\FX I-01`、`D:\自動売買専用MT5`）。Discord のURLは、T13でPCの .env への入れ方を案内してから入れてもらう（チャットには送らない）
  - 発注まわりの細部（約定価格から損切り幅を取る、予定が切れたら新規なし など）は案のまま設定してあり、T15のレビューまでに変えられる（docs/spec_live.md 7章）
- T10（MT5の入口（読み取りだけ）と偽のMT5、履歴への足の追加、経済カレンダーの更新方法の確認）完了（2026-12-24）
  - 仕様と確かめたことは docs/spec_mt5_reader.md。入口は `fxsys.execution.mt5_reader`（`MT5Reader` の形、本物の `RealMT5`、`ensure_demo`、時刻の変換）、偽のMT5は `fxsys.execution.fake_mt5.FakeMT5`、履歴は `fxsys.execution.history`（`init_history` で data/processed から作り、`update_history(reader, settings, cfg, now_utc)` で確定足を足す）。発注の関数は無い（テストで確かめている）
  - 履歴の決まり: 足すのは確定足だけ、履歴にある足は書き換えない（最後の2日ぶんを取り直して値が違えば止まる）、欠落は補完せず一覧で返す、一度に240本を超えたら止まる、1ペアでも止まれば全ペア保存しない
  - T11でやること: `run_rule`・`load_context` の読み込み先を data/live の履歴に向ける（H4・D1 は保存していないので、H1から作るか `rule_bars` を確かめる）。要確認の欠落（足がまだ届いていない）があるあいだは判定を進めずにやり直す
  - **PCでの確認が残っている**（ユーザーの操作か了承が要る）: `D:\FX I-01` で `python -m fxsys.execution.check_read --out logs/live/check_read.txt` を1回動かす（読み取りだけ。docs/spec_mt5_reader.md 5章）。見る点は、MT5から直接取った足が今の足と同じか、GBPUSD のH1が最新まで取れるか（fx-strategy-data の GBPUSD_H1.csv は毎回約2日遅れている）、残高・通貨・tick_value
  - **経済カレンダー**: MetaTrader5 の Python パッケージではカレンダーが読めず、MT5の中で動くスクリプトでの書き出しが要る。今の calendar.csv には先の予定が無い（2026-12-15 まで）ので、段階A（T14）の前に更新の仕組みが要る。元の書き出しスクリプト（FXD_ExportCalendar.mq5）は 2026-12-24 にユーザーが共有した。終わりが実行した時刻なので、そのままでは先の予定が出ない。`tools/mt5/I01_ExportCalendar.mq5` は元のスクリプトを土台に、先の予定（60日先まで）・ずれの列・置き換え保存だけを足したもので、PCでのコンパイルと実行は未確認。2026-12-24 ユーザー了承: PCでの作業（読み取りの確認を1回動かす、カレンダーの書き出しの確認）をしてよい。Python 側は `utc_offset_h` 列の読み取りと `calendar_coverage`（先の予定がどこまであるか）を足した
  - **PCでの確認の結果（2026-12-24、docs/spec_mt5_reader.md 4章・5章）**: 読み取りは正しくできた（demo・JPY・残高500万円）。GBPUSD のH1の遅れは sync_mt5.py 側の原因で、元データは直した（fx-strategy-data 35f205a）。data/processed の作り直しは未（T14の前に、結果の表と一緒に）。カレンダーのスクリプトは、米国が一度に取れなかったので1年ずつ取る形に直し、PCで実行して 2027-02-19 までの予定が入ることを確かめた。書き出し先は D: のMT5のデータフォルダの MQL5\Files\calendar.csv。毎日の更新（MT5のサービス）と読む場所はT14で入れる。ライブの読み取りには「最後の足が今の足まで届いたか」の確認が要る
- T11（毎時の判定。空運転の中身）完了（2026-12-24）
  - 仕様と確かめたことは docs/spec_hourly.md。台帳は `fxsys.execution.ledger.build_ledger(h1, cfg, calendar, asof, forming)`、毎時の判定は `fxsys.execution.hourly.run_hourly`（1回）と `run_hourly_with_retry`（足がそろうまで取り直す）。発注はしない
  - 過去の足を1本ずつ与えた確認は `python -m fxsys.execution.replay --start … --end …`。毎時の台帳が、バックテストの「その時点で分かっていた形」と一致する（テストは平日27時間と週末をまたぐ75時間）
  - 先読みをしない決まり: 確定したH1だけ、4時間足は閉じたものだけ、今動いている足は始値だけ。損切り・利確は届いた足が閉じてから決済済みにする
  - 足が届いていないペアがあるあいだは判定を進めない（`status=retry`。20秒おきに6回まで取り直す。config の `live.run.data_retries`）
  - **口座のリスク管理の決済時刻**: ライブの台帳は、損切り・利確を「届いた足が閉じた時刻」に決済したものとして上限・停止を数える（`effective_exit_time`）。2026-12-24 に、T7のレポートと検証レポートも同じ数え方で作り直した（`backtest.portfolio_exit_known: bar_close`。`bar_start` で元の数え方に戻せる）。検証期間の値（PF 1.45、勝率 43.9%、214回）と7項目の判定は同じで、全期間の最大DDが 12.6%→12.8%、検証PF÷学習PF が 1.29→1.31、全期間のPFが 1.24→1.23。変更前と変更後の表は docs/report_T7.md の最初。作り直しは調整役のAIの判断で進めたもので、ユーザーの決定ではない（元に戻せる）。統合候補タブの「数値の出所」の最大DDは、ユーザーの了承（2026-12-24）を得て 12.6%→12.8% に書き換えた（この1か所だけ）。上の T7 の項にある 12.6% などは作り直す前の値
  - 経済カレンダーの予定が切れているあいだは、新規に `blocked=calendar_stale` が付く（今の calendar.csv は 2026-12-15 まで）。T14の前に更新が要る
  - T12でやること: MT5の残高と銘柄の情報からロットを出す（台帳の `sl_pips` を使う）、最小ロットの切り捨て、有効証拠金での日次・月次・最大DDの停止。T15に残したこと（入らなかった取引を覚える仕組み、4時間足ルールの損切りの時間差）は docs/spec_hourly.md 7章
- T12（ロット計算、最小ロットの切り捨て、有効証拠金での停止）完了（2026-12-25）
  - 仕様と確かめたことは docs/spec_lot_stops.md。ロットは `fxsys.execution.sizing.calc_lot`、停止は `fxsys.execution.stops.update_stops`、毎時の判定への組み込みは `fxsys.execution.hourly.size_and_block`。発注はしない
  - ロット = MT5の残高 × 0.3% ÷（損切り幅 × 1ロットの1pipの金額）を 0.01 の刻みに切り捨て。1pipの金額はMT5の tick_value から出す（USDJPY・EURJPY は1ロットで1,000円）。最小ロットに届かなければ見送る（`below_min_lot`）。残高500万円なら、過去の665回でロットは 0.04〜1.64、最小ロット未満は0回
  - 停止は有効証拠金（含み損益込み）で毎時判定する: 日次−3%（`live_daily_stop`）、月次−6%（`live_monthly_stop`）、最高値から−15%で全停止（`live_dd_halt`。手で解くまで戻らない）。区切りはNY17時。状態は data/live/risk_state.json。止めるのは新規だけ
  - 毎時の actions に `lot`・`risk_money` が付き、ライブだけの理由で入らない新規は `blocked` に理由が付く（予定切れ → 停止 → 最小ロット未満の順）。台帳は変えていない（バックテストと同じ取引のまま）
  - T13でやること: Discord の通知（シグナル、見送り、停止、エラー、動いている印、日次のまとめ）と日次の記録。**ユーザーに、PCの .env への Discord のURLの入れ方を最初から案内する**（サーバー作成とウェブフックURLの取得から。URLはチャットに送らせない。docs/spec_live.md 7章）。T14・T15に残したことは docs/spec_lot_stops.md 6章
- T13（Discord 通知と日次の記録）完了（2026-12-25）
  - 仕様と確かめたことは docs/spec_notify.md。通知は `fxsys.execution.notify`（`notify_hourly(result, settings, cfg, sink)` を毎時の判定のあとに呼ぶ。例外は `notify_error`）、日次のまとめは `fxsys.execution.daily`。送り先は `make_sink(load_secrets(...), settings)`、テストは偽の送り先 `MemorySink`。発注はしない
  - 送るもの: 新規・決済、見送り、有効証拠金での停止（1回だけ）、エラー・注意（同じ文は6時間あける）、動いている印（24時間ごと）、日次のまとめ（毎朝7時を過ぎた最初の回）。通知に失敗しても毎時の判定は止めない。送った印は data/live/notify_state.json、送った文は logs/live/notify_YYYYMM.jsonl
  - 日次のまとめは、終わった取引日（NY17時区切り）の毎時の記録を、今の履歴で作り直した台帳（バックテスト）と1件ずつ比べる。記録の欠けた時刻と違いが文で出る。logs/live/daily/ に残る。毎時の記録にスプレッド（`spread_pips`）を足した。約定価格の差はT15から
  - **Discord の設定は完了（2026-12-25）**: ユーザーがPCの `D:\FX I-01\.env` にURLを入れ、`python -m fxsys.execution.notify --check` がOK、`--test` で Discord に「I-01 通知テスト」が届いた（本物の送信を確認）。PCで動かすときは、先に `set PYTHONPATH=src` が要る（無いと `No module named 'fxsys'`。T14の bat に入れる）。手順は docs/spec_notify.md 5章
  - T14でやること: 毎時の入口（bat、タスクスケジューラ）で `run_hourly_with_retry` → `notify_hourly`、例外は `notify_error`。起動時の点検（口座、時刻、履歴の欠落、.env のURL）。経済カレンダーの毎日の更新と読む場所。全停止を解く手順。docs/spec_notify.md 7章、docs/spec_lot_stops.md 6章
- I-01データの作り直し（T14の前の準備。2026-12-26 完了）
  - data/processed を fx-strategy-data e304968（2026-12-24 16:00 UTC の足まで。4ペアとも同じ長さ）で作り直した。前からあった足は、作りかけだった GBPUSD の1本（2026-12-16 02:00 UTC）を除いて同じ値。欠落の「要確認」は 0 件。補助スキル market-data-hygiene の点検は 4ペアとも不合格 0（週末の欠落と、前からある値飛びの注意だけ）
  - 結果の表4つ（docs/reproduction_T5.md、docs/reproduction_T6.md、docs/report_T7.md、docs/report_I-01.md）を作り直した。コード・設定・合格基準は変えていない。基本の設定の検証期間は PF 1.45→1.43、勝率 43.9%→43.8%、214回→217回、Sharpe 0.83→0.76、検証PF÷学習PF 1.31→1.30、全期間の最大DD 12.8% のまま。7項目の判定は同じ（5項目を満たし、勝率と年の割合の2項目が未達）。更新前と更新後の表は docs/report_T7.md の最初。**上の T5〜T11 の項にある値は、それぞれの時点（2026-12-18 までのデータ）のもの**
  - 既存PFとの差: 時間帯なし3条件は −7.5%→−8.4%。比較用の堅牢4条件は −10.2%→−11.4%、堅牢4＋序盤除外は −10.7%→−12.0%（1.96→1.72）。ユーザーが 2026-12-22 に認めたずれ（元データの時刻修正）に、増えた6日分の取引が足されたもの
  - 統合候補タブは、ユーザーの了承（2026-12-26）を得て書き換えた: I-01 の行の 直近検証の勝率 43.9%→43.8%、直近検証のPF 1.45→1.43、数値の出所の検証回数 214回→217回（H2〜J2 の3か所だけ。採点の列と更新ログは触っていない）
  - 経済カレンダー（data/processed/calendar.parquet）は作り直していない。fx-strategy-data の calendar.csv は 2026-12-15 までのままで、先の予定が入った新しいファイルはPCのMT5のフォルダにだけある（T14で読む場所と毎日の更新を入れる）。このため、2026-12-16 以降の足にはバックテストでカレンダーの停止がかかっていない
  - 元データの最後の足は 2026-12-24 16:00 UTC（クリスマス前の早じまい）。ライブの履歴（data/live）を `init_history` で作ったあと、足りない足は `update_history` がMT5から足す
- T14（空運転の起動）: **完了（2026-12-26）。PCでの設定も終わり、段階A（空運転）は 2026-12-26 21:00（日本時間）の回から始まった**
  - 仕様と手順書は docs/spec_run_live.md。毎時の入口は `python -m fxsys.execution.run_live`（タスクスケジューラからは `tools/windows/run_hourly.bat`）。前の回が動いていないか確かめる → 足が閉じて20秒待つ → MT5につなぐ → 経済カレンダーを読む → 起動時の点検 → `run_hourly_with_retry` → `notify_hourly`。例外は `notify_error`。発注はしない
  - 起動時の点検: デモ口座でない・最小ロットの刻みが設定と違う・履歴が無い・カレンダーが読めない、は止まって通知。PCの時計の遅れ、URLなし、カレンダーの場所なし・3日以上更新なし、空運転なのに目印付きのポジション、は注意として通知
  - 経済カレンダーは、MT5が書き出す `MQL5\Files\calendar.csv` をそのまま読む（場所は `.env` の `I01_CALENDAR_CSV`）。毎日の更新はMT5のサービス `tools/mt5/I01_CalendarService.mq5`（**PCでのコンパイルと実行は未確認**。書き出しの中身は確認済みの I01_ExportCalendar と同じ）
  - 人が動かす操作: `--check`（点検だけ）、`--init`（data/live の履歴を作って今まで足す）、`--clear-halt --yes`（最大DDの全停止を解く。ユーザーが見直したあとだけ）
  - **PCでの設定（docs/spec_run_live.md 5章。ユーザーの操作か了承が要る）**: git pull → `.env` に `MT5_TERMINAL_PATH` と `I01_CALENDAR_CSV` → MT5にサービスを登録（画面操作）→ `--init` → `--check` → bat を1回 → タスクスケジューラに登録。**2026-12-26 に全部終わった（結果は docs/spec_run_live.md 5.1）**: サービスはエラー0でコンパイルでき、5か国とも取得。`--init`・`--check` はOK、bat の1回目で Discord に届き、タスクスケジューラ `I-01 hourly` の最初の自動実行（21:00）も exit 0。土曜で市場が閉じているので、足を足しての判定は 2026-12-28（月）の再開後が最初。`--init` の1回目はMT5の起動直後で EURJPY の1本が違って止まり、やり直しで通った（MT5の起動直後に出うる）
  - 残っていることは docs/spec_run_live.md 8章（PCの時計が進んでいる場合は点検で見つけられない、など）
- 週明けに空運転が止まった不具合の修正（2026-12-28）
  - 2026-12-28（月）9時（日本時間）の回から、「EURJPY: 履歴とMT5で値が違う足が1本ある」で毎時止まった。週明け最初の足を、MT5が受け取り終える前の値（ティック 306。あとで 1011）で履歴に保存したため。その日の1本はPCで控えを取って取り直した
  - 直したこと（docs/spec_mt5_reader.md 3.1）: ①足す前に5秒待ってもう一度取り、値が同じ足だけを足す（違えば取り直し） ②閉じて6時間以内で、MT5のティックが増えた食い違いだけは、MT5の値に置き直して続ける（前の値は data/live/revised_bars.jsonl に残し、Discord に知らせる） ③それ以外の食い違いは今までどおり止まる。設定は `live.run.settle_wait_sec`・`revise_window_hours`
  - 戦略の条件、合格基準、リスク設定、`live.mode`（dry_run）、発注のコード（mt5_trader.py・orders.py）は変えていない。PCへの反映は `D:\FX I-01` で git pull だけ
- T15（発注と照合。デモ口座のみ）: **完了（2026-12-27。PR #31 をユーザーがマージした）。PCでの発注の確認も 2026-12-28 に済み（下）**
  - 仕様は docs/spec_orders.md。MT5に注文を送るコードは `src/fxsys/execution/mt5_trader.py` だけ（`RealMT5Trader`。どの注文も、送る直前に口座を読み直し、demo でなければ送らない。設定では外せない）。照合と発注の手順は `fxsys.execution.orders.execute`、偽のMT5は `fxsys.execution.fake_trader.FakeTrader`
  - **マージしても発注は始まらない。** `live.mode` は `dry_run` のままで、毎時の入口は `demo` のときだけ `execute` を呼ぶ。`demo` への切り替えはT16でユーザーが行う
  - 動き: 新規はその足で入ると決まった取引だけ（発注の直前の残高でロットを出し直し、損切りを必ず付け、約定価格から置き直す）。台帳で終わった取引のポジションは閉じる。MT5側で先に閉じたポジションと、入らなかった取引（失敗、停止スイッチ、遅れ、見送り）は `data/live/orders_state.json` に覚え、あとから入らない。目印（magic 10101）の無いポジションには触らない。記録は `logs/live/orders_YYYYMM.jsonl`、日次のまとめに「発注（デモ）」の行
  - 手動の停止スイッチ: `D:\FX I-01\STOP` というファイルがあるあいだ、新規の発注をしない（閉じる注文は送る）
  - **2026-12-27 ユーザー了承（docs/decisions.md）**: 入る足を過ぎた取引にはあとから入らない／台帳で損切り・利確に届いた取引は、MT5に残っていれば成行で閉じる／停止スイッチは新規だけ止める／`I01 ` で始まる文の、対応する取引が無いポジションは閉じる
  - **PCでの発注の確認は済み（2026-12-28、結果 OK）**: ユーザーが `check_order --yes` を1回動かし、デモ口座で USDJPY 買い 0.01ロットを建ててすぐ閉じた（損益 -27円、残ったポジション・注文は無し）。損切り・利確の置き直しは、約定価格が送った値と同じで動かなかったので、本物のMT5では未確認（段階Bで見る）。D: のMT5の「外部Python APIを介した自動売買を無効にする」のチェックは 2026-12-27 に外した。結果は docs/spec_orders.md 6.1
  - **次は T16（デモ発注の試運転: 段階Aのまとめ、発注を有効にする手順）。段階A（5営業日ほど）の結果と、PCでの発注の確認が前提。**
- T17（運用中の監視）完了（2026-12-27）
  - 仕様は docs/spec_monitor.md。SPRT は `fxsys.risk.sprt`、監視の表と週次のまとめは `fxsys.execution.monitor`（`python -m fxsys.execution.monitor` で表示）。金曜の日次のまとめのあとに、週次のまとめと監視の表が Discord に届く。どれも知らせるだけで、発注や停止の動きは変えない
  - 基準は、検証期間（2024年〜）で監視の開始日より前に終わった口座の取引（216回、勝率 43.5%、PF 1.43、平均 +0.112R）。運用中の取引は、開始日（`live.monitor.start`。今は段階Aの 2026-12-26）以降の台帳の取引
  - **SPRT の α＝0.05・β＝0.20 と、「悪くなった」の置き方（平均 −0.112R、勝率 38.1%）は、2026-12-27 にユーザーが案のまま使うと決めた（docs/decisions.md）。** 判定は通知だけで、自動では止めない。判定が出るまでの目安は約70〜100回で、半年の取引は約36回なので、6か月のあいだに判定が出ることは少ない（大きな悪化なら十数回で出る）
  - 中間判定の表は docs/dev_plan.md の P2 の条件を今の値と並べるだけ。「滑り」「照合エラー」の想定内の数値は決まっておらず、ユーザーが判定する
  - T16でやること: 監視の開始日を6か月のフォワードの開始日に書き換える
- T16（デモ発注の試運転）: **進行中。結果待ちでない部分（段階Aのまとめを出す道具、発注を有効にする手順書、様子見の確認項目）は 2027-01-02 に作った。段階Aのまとめはまだ出していない。`live.mode` は `dry_run` のまま**
  - 仕様と手順は docs/spec_stage_b.md（1章に T16 の流れと、どこまで済んだかの表）。発注のコード、設定、合格基準、リスク設定は変えていない
  - 段階Aのまとめ: PCの `D:\FX I-01` で `python -m fxsys.execution.stage_a --start 2026-12-28 --end …`（先に `set PYTHONPATH=src`）。記録を読むだけで、MT5にはつながない。docs/spec_P2.md 1章の3つの条件（営業日の数、バックテストとの一致、止まらずに動く）を記録から数えて並べ、日ごとの表、違い、記録の無い時刻、エラーの通知、置き直した足、スプレッドを出す。結果は `logs\live\stage_a\`。進むかどうかは決めない（ユーザーが判定）
  - 日次のまとめ（`fxsys.execution.daily.build_summary`）は、作った台帳を受け取れるようにしただけで、出る値は同じ（`load_h1_and_ledger`）
  - **次にすること**: ①PCで段階Aのまとめを出す（読み取りだけ。PC作業なのでユーザーの了承が要る。市場が開いていた日が5日になるのは 2027-01-04（月）の取引日が終わる 1/5 朝7時すぎの見込み）→ 結果を docs/spec_stage_b.md 2.1 に書く ②ユーザーが段階Bへ進むかを判定 ③進むなら、`live.mode` を `demo` に変えるだけのPRを作る（**発注を有効にする変更なので、ユーザーがマージする**）→ PCでの手順は同文書 3章（`STOP` を置いて取り込み、点検、1回通してから `STOP` を消す）④様子見（1〜2週間。同 4章）のあと、ユーザーが6か月のフォワードの開始日を決め、`live.monitor.start` を書き換える
  - 先に分かっていること: 2026-12-28 の日本時間9時・10時の2回は判定の記録が無い（上の「週明けに空運転が止まった不具合」）ので、「止まらずに動く」は「満たさない」と出る見込み。どう見るかはユーザーが判定する
  - **日次タスクで進められるものは、PCでのまとめ（①）が出るまで無い**
- 決定事項: docs/decisions.md
- 仕様: docs/spec_I-01.md（タスク一覧T1〜T8、P2のT9〜T17）、docs/spec_P2.md、docs/spec_live.md、docs/spec_mt5_reader.md、docs/spec_hourly.md、docs/spec_lot_stops.md、docs/spec_notify.md、docs/spec_run_live.md、docs/spec_orders.md、docs/spec_monitor.md、docs/spec_stage_b.md、docs/spec_common.md
- フェーズ: docs/dev_plan.md

## 関連する資料（Googleドライブ・スプレッドシート）
- 統合スプレッドシート「FX AI自動売買 統合検討」id 1YKddeEQXrmeDLr9p_aNMke-fdQCfG0QKLdsen5-N_Yc（戦略エビデンス、評価基準、開発ロードマップ、準備物チェック、更新ログ）
- 「FX戦略ノウハウ集」id 12K1xQ09n-Hbqbv31VD93-vgKjW3NEDm3H84qmItd2UQ（MT5検証・環境分析。再現の比較先）
- 仕様書フォルダ id 1HkGNfIK3li47Ed0MjzrYwV0UB9jBDVxL（00共通資料、I-01〜I-04）
- 評価の採点と重みは検討用プロジェクトの定期レビュー（火・金）が管理する。開発側は変えない

## 新しいプロジェクトでの設定
1. プロジェクト設定でリポジトリ kame48694062-coder/fx-system-i01（push）と kame48694062-coder/fx-strategy-data（read）を追加する
2. Google Drive・Google Sheets のコネクタを使えるようにする（スプレッドシート更新に使う。なくても開発は進む）
3. 下の「毎日の開発タスク」を、新しいスレッドで毎日起動する定期タスクとして設定する（例: 毎朝7:13 JST）
4. 動き出したら、検討用プロジェクトに残っている一時停止中の同名タスク「I-01 開発 日次タスク（fx-system-i01）」を削除する

## 毎日の開発タスク（定期タスクの指示文）
I-01 FX自動売買システムを毎日1タスクずつ開発する定期実行です。
1. GitHub kame48694062-coder/fx-system-i01 を付けてcloneし、CLAUDE.md、docs/handoff.md、docs/decisions.md、docs/spec_I-01.md、docs/spec_common.md、docs/dev_plan.md を読む。
2. 価格データは kame48694062-coder/fx-strategy-data の mt5/ を読む（読み取りのみ）。
3. mainと既存PRを見て、docs/spec_I-01.md のタスク一覧で未完了の最も若いタスクを1つだけ進める。
4. 1タスク1ブランチ1PR、テスト付き。kame48694062-coder をassigneeにする。CIが通ったらスカッシュマージする。
5. CLAUDE.md の「止まる条件」に当たるときはマージせず止めて、ユーザーに確認する。決定事項（docs/decisions.md）は変えない。
6. 終わったら docs/handoff.md の「現在の状態」を更新する（同じPRに含める）。フェーズの区切りでは統合スプレッドシートの開発ロードマップと更新ログも更新する。
7. 日本語で短く報告する: 完了したタスク、PRリンク、次のタスク、止まった理由とユーザーにしてほしいこと。
