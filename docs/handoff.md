# 引き継ぎ（別プロジェクトで開発を続けるための手順）

2026-12-19、検討用プロジェクト「FX システム統括検討」で開発の進め方を決め、このリポジトリを作った。開発はユーザーの希望で別プロジェクトに分けて進める。新しいプロジェクトはこのリポジトリだけを見れば始められるように、必要なことをここに書く。

## 現在の状態
- T1（構成、CLAUDE.md、設定、pytest、CI）完了
- T2（足データの取り込み）完了
  - 4ペアのH1・H4・D1を data/processed/ にParquetで保存（2019-01-02〜2026-12-18、元データの commit は data/processed/manifest.json）
  - 作り直し: `python -m fxsys.data.ingest --src ../fx-strategy-data/mt5`。読み込みは `fxsys.data.ingest.load_bars(symbol, timeframe)`
  - 欠落一覧: docs/data_gaps.md（data/processed/gaps.csv）。年末年始・クリスマスの休場のみ。要確認は GBPUSD の末尾47本（2026-12-16 03:00 UTC 以降が元データに無い）
  - time は足の始まり（UTC）。H4・D1はサーバー時間区切りで、n_h1 列に含まれるH1の本数が入る
- T3（指標と環境タグ）完了
  - 指標は `fxsys.features.indicators`、環境タグは `fxsys.features.env_tags.load_env_tags(symbol)`（H1の1本ごとに1行）。定義は docs/spec_env_tags.md
  - 環境タグは元の環境分析のコードと突き合わせ済み（2026-12-21。env_analysis.py と engine.py の全文は https://claude.ai/artifact/5UuDoYewiWW6TkAb8jb3gX ）: 4時間足はUTC 0・4・8…時区切り、日足はUTC22時区切り（どちらもH1から作る。T2の H4・D1 とは別）、EMA20・50・100・200、ATRは係数1/14の指数平均、250日中央値、時間帯は欧米重複がNY8〜12時。前回値幅の round3.py は未入手。残る違いは docs/spec_env_tags.md の「元コードとの突き合わせ」
  - T5で使う engine.py の決まり（EMAは最初の足から、ボリンジャーは標本標準偏差、コストは往復 USDJPY 1.6・EURJPY 2.0pips）も同じ節に書いた
- T4（約定シミュレータとコストモデル）完了
  - `fxsys.backtest.simulator.simulate(bars, signals, pip_size, cost)` が取引一覧を返す。シグナル表は `make_signals(index)` に entry（±1）・sl_dist・tp_dist・exit_long・exit_short を入れる。コストは `CostModel.from_config(cfg["cost"], "judge" または "ref")`
  - 約定とコストの決まりは docs/spec_backtest.md。スリッページとスワップは config で 0（未設定）のまま。値を入れるときはユーザーに確認する
- **T5（6ルール＋比較用S12の実装と、既存PFの再現）は途中で、ユーザーの確認待ち**（2026-12-21、PR #8。マージしていない）
  - 7ルールを実装した（`src/fxsys/strategies/`、定義は docs/spec_rules.md）。`fxsys.strategies.runner.run_rule(rule_id, cfg, cost)` で取引一覧が出る
  - 既存PFとの比較は docs/reproduction_T5.md（`python -m fxsys.reports.reproduce` で作り直す）。比較先は docs/reference_results.md と config/reference_i01.yaml
  - 10%以内で再現できたのは S01（tp_k=3.0 のとき）・S08・S02。S07 の検証、S18（2組）、S12 が10%を超えてずれている
  - 止まっている理由と確認事項: ①元の検証の戦略コード（各ルールのシグナルを作る部分）が未入手で、S18・S12・S07 の定義を確定できない ②S01 の比較先は tp_k=3.0 と見られ、仕様書の 4.0 と違う。どちらを使うか ③4時間足をUTC区切り（既存PFと同じ）にするかサーバー時間区切り（MT5と同じ）にするか
  - 次の回は、ユーザーの回答が来ていれば PR #8 の続きをする（定義を直し、tests/test_reproduce.py の NOT_REPRODUCED から外す）。回答が無ければ PR には手を加えず、状況だけ報告する。T6以降はT5の取引一覧に依存するので先に進めない
- 決定事項: docs/decisions.md
- 仕様: docs/spec_I-01.md（タスク一覧T1〜T8）、docs/spec_common.md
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
