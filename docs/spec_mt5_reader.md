# MT5の入口（読み取りだけ）と履歴への足の追加（T10）

2026-12-24 作成。docs/spec_live.md 1章の「MT5から確定足を取り、手元の履歴に足す」部分の実装と、経済カレンダーの更新方法について確かめたこと。発注・変更・決済のコードは含まない（T15で別のファイルに作り、ユーザーがマージする）。売買ルール、フィルター、合格基準、リスク設定は変えていない。

## 1. 構成
| ファイル | 中身 |
|---|---|
| `src/fxsys/execution/mt5_reader.py` | 入口の形 `MT5Reader`（口座、銘柄、ポジション、H1の足、最後の値動きの時刻）。本物の `RealMT5`、時刻の変換、`ensure_demo`（demo 以外なら止まる） |
| `src/fxsys/execution/fake_mt5.py` | 偽のMT5 `FakeMT5`。手持ちの足を入れて時計を進めると、その時刻までの足だけが見える。T11（過去の足を1本ずつ与える確認）でも使う |
| `src/fxsys/execution/history.py` | 履歴（`data/live/{ペア}_H1.parquet`）を作る・足す。`init_history`、`update_history` |
| `src/fxsys/execution/check_read.py` | PCで1回動かす読み取りの確認（5章） |
| `tools/mt5/I01_ExportCalendar.mq5` | 経済カレンダーを書き出すMT5のスクリプト（案。4章） |

`RealMT5` が MetaTrader5 パッケージで使う関数は、initialize・shutdown・account_info・symbol_select・symbol_info・symbol_info_tick・copy_rates_range・positions_get だけ。`symbol_select` は銘柄を気配値表示に出すだけで、売買には関わらない。テスト（tests/test_mt5_reader.py）で、`src/fxsys/execution/` に発注の呼び出しが無いことを確かめている。

MT5への接続は、`.env` に口座番号・パスワード・サーバーが入っていればそれでログインし、無ければ、MT5で今ログインしている口座につながる（fx-strategy-data の sync_mt5.py と同じ）。どちらの場合も、口座の種類が demo でなければ何もしない。

## 2. 時刻の変換
- MT5の足の時刻は「サーバー時間をUTCとみなした秒」。XMのサーバー時間は、欧州の夏時間中が UTC+3、それ以外が UTC+2
- 規則は fx-strategy-data の `scripts/sync_mt5.py`（毎日の足の書き出し）と同じにした。同じ規則でないと、ライブで足した足とバックテストの足の時刻がずれる
- テスト: 2019年からの4ペアの全部の足（約4.9万本ずつ）で、規則から出したずれが元データの `server_time − time` と一致する
- 履歴の `time` は足の始まり（UTC）、`server_time` は同じ足のサーバー時間。data/processed の H1 と同じ列・同じ型

## 3. 履歴に足を足す決まり
1. **最初の履歴は data/processed の H1 を写して作る**（`init_history`）。すでにある履歴は作り直さない
2. **足すのは、履歴の最後より新しい確定足だけ。** 確定足とは、足の終わり（始まり＋1時間）がPCの時計（UTC）以前のもの。動いている途中の足は入れない。PCの時計がずれていると判定が狂うので、`clock_skew_seconds`（PCの時計とMT5の最後の値動きの差）を起動時の点検（T14）で見る
3. **履歴にある足は書き換えない。** 毎回、履歴の最後の2日ぶんをMT5から取り直し、始値・高値・安値・終値が同じことを確かめる。違う足や、履歴に無い過去の足がMT5にあれば、止まる（`HistoryError`）。黙って直さない。直すときは data/processed を作り直してから履歴を作り直す
4. **欠落は補完せず、一覧で返す。** 取引時間内（config の `data.session`）なのに足が無い時刻を、履歴の最後の足から「今の時点で確定している最後の足」まで数える。年末年始・クリスマス（`data.holidays`）に重なるものは休場、それ以外は要確認（T2と同じ分類）。足が閉じたのにMT5にまだ届いていない場合も、末尾の要確認の欠落として出る。毎時の実行（T11）は、要確認の欠落があるあいだは判定を進めずにやり直す作りにする
5. **一度に足す足が240本（`live.run.max_catchup_bars`）を超えたら止まる**（`CatchupLimitError`）。最初に履歴を作るときなど、人が確かめたうえで上限を外すときだけ `max_catchup_bars=None` を渡す
6. **どれか1ペアでも止まる条件に当たれば、どのペアも保存しない。** ペアごとに履歴の長さがずれないようにするため。保存は、別名で書いてから置き換える（書いている途中でPCが止まっても元のファイルは壊れない）
7. 4時間足・日足は保存しない。バックテストと同じ関数がH1から作る（T11で、`run_rule` の読み込み先を data/live に向ける）

分かったこと: fx-strategy-data の GBPUSD_H1.csv は、毎日の書き出しのたびに他のペアより約2日（47本）遅れている（2026-12-23 の書き出しで、他の3ペアは 12-23 01:00 UTC まで、GBPUSD は 12-21 02:00 UTC まで）。5分足は遅れていない。MT5が GBPUSD のH1だけ古いところまでしか返していない可能性があり、その場合ライブでは4の「要確認の欠落」として止まる。5章のPCでの確認で、MT5から直接取った GBPUSD のH1が最新まであるかを見る。

## 4. 経済カレンダーの更新方法（確かめたこと）
- **MetaTrader5 の Python パッケージには、経済カレンダーを読む関数が無い。** カレンダーが読めるのは、MT5の中で動くプログラム（MQL5 の CalendarValueHistory など）だけ
- 今の `calendar.csv` は、ユーザーのPCのMT5のスクリプト `FXD_ExportCalendar.mq5` で書き出したもの（2026-12-24 にユーザーが共有）。fx-strategy-data には 2026-12-15 に手でアップロードされていて（コミット 0f71c14）、毎日の足の書き出し（update_mt5_data.bat）はカレンダーを更新しない。もう1つの `FXD_ExportMarkets.mq5` は5分足と銘柄一覧の書き出しで、カレンダーは扱わない
- 元のスクリプトは、終わりの時刻を実行した時刻（`TimeCurrent()`）にしている。先の予定が出ないのはこのためで、そのまま動かし直しても先の予定は入らない。出力は UTF-16 のCSV、列は time,country,currency,event,importance,actual,forecast,previous,impact、時刻はサーバー時刻、国は US・JP・EU・GB・CN、重要度は中以上。取り込み側（`fxsys.data.calendar`）が読む列・文字コード・時刻の形式と合っている
- **今のファイルには先の予定が1件も無い**（最後の行が 2026-12-15）。`live.calendar.on_stale: block_new`（予定が切れているあいだは新規なし。案）のままだと、更新するまで空運転でも新規が全部止まる。**段階A（T14）の前に更新の仕組みが要る**
- MQL5の CalendarValueHistory は、終わりの時刻を先の日付にすると、まだ発表されていない予定も返す。時刻はサーバー時間（公式の説明: https://www.mql5.com/en/docs/calendar/calendarvaluehistory ）。今のファイルが「年間を通して UTC+2」なのは、書き出した時点（12月）のサーバー時間のずれが全部の行に当たっているためで、夏に書き出すと全行が UTC+3 になる

### 更新の案
1. MT5の中で `tools/mt5/I01_ExportCalendar.mq5` を動かして、calendar.csv（MT5のデータフォルダの `MQL5/Files/`）を書き出す。元のスクリプトをそのまま土台にして、3点だけ変えた: ①終わりを「今＋60日」にして先の予定も出す ②書き出した時点のずれの列 `utc_offset_h` を足す ③別名で書いてから置き換える（1か国でも取得に失敗したら前のファイルを残す）。開始日の初期値は、今のファイルに合わせて 2019-01-01。売買の関数は使わない
2. Python 側は、`utc_offset_h` 列があればそれを使って UTC に直す（`fxsys.data.calendar.read_calendar_csv`）。米雇用統計が NY 8:30 になるかの点検は今までどおり行う
3. 先の予定がどこまであるかは `calendar_coverage(cal, now, max_age_days)` で見る。7日先（`live.calendar.max_age_days`）より近くまでしか無ければ「切れている」と判定する
4. 毎日の更新は、スクリプトを「サービス」（チャート無しでMT5が常に動かすプログラム）にして1日1回書き出す形にする。T14（空運転の起動）の手順に入れる

**まだ確かめていないこと**: `I01_ExportCalendar.mq5` はPCでのコンパイルと実行をしていない（クラウドにはMT5が無い）。元のスクリプトから変えた行は少ないが、PCで1回動かして、①コンパイルが通る ②今の calendar.csv と同じ期間の行が同じになる ③先の予定が入る、を確かめてから使う。

## 5. PCでの確認（1回）
`D:\FX I-01` のこのリポジトリで、MT5（`D:\自動売買専用MT5`）を起動してデモ口座にログインした状態で動かす。発注はしない。履歴やMT5の設定は書き換えない。

```
python -m fxsys.execution.check_read --out logs/live/check_read.txt
```

出るもの: 口座の種類（demo か）・通貨・残高、PCの時計とMT5の時刻の差、4ペアの銘柄の情報（最小ロット、刻み、1ロットの通貨数、tick_value）、MT5の確定足が data/processed の最後の2日ぶんと同じ値か、足されるはずの本数と欠落。口座番号とパスワードは表示しない。結果が「OK」なら、T10のPC側の確認は完了。

確認で見たい点: ①MT5から直接取った足が、fx-strategy-data 経由の足と同じ値・同じ時刻になる ②GBPUSD のH1が最新まで取れる ③残高と通貨（T12のロット計算に使う。ユーザーの報告は円建て500万円） ④tick_value（1pipの金額の計算に使う）
