//+------------------------------------------------------------------+
//| I01_ExportCalendar.mq5  (スクリプト)                               |
//| MT5の経済カレンダーから、指定した国の指標(重要度「中」以上)を           |
//| MQL5/Files/calendar.csv に書き出す。時刻はサーバー時刻。              |
//| 売買・注文の関数は使わない。docs/spec_mt5_reader.md 4章。            |
//|                                                                  |
//| 元のスクリプト FXD_ExportCalendar.mq5（ユーザーが 2026-12-24 に共有） |
//| から変えた点は3つ:                                                 |
//|  1. 終わりを「今」から「今 + DaysAhead 日」にした（先の予定も出す）    |
//|  2. 最後に utc_offset_h 列（書き出した時点のサーバー時刻とUTCのずれ） |
//|     を足した（Python 側が読む）                                     |
//|  3. 別名で書いてから calendar.csv に置き換える                       |
//|     （読む側が書きかけのファイルを読まないように）                    |
//| 列・国・重要度・値の書き方は元のスクリプトと同じ。                     |
//| 注意: 2026-12-24 時点でPCでのコンパイルと実行は未確認。              |
//+------------------------------------------------------------------+
#property script_show_inputs

input string   Countries     = "US,JP,EU,GB,CN";
input datetime StartDate     = D'2019.01.01 00:00';
input int      DaysAhead     = 60;                          // 今から何日先の予定まで出すか
input bool     IncludeLow    = false;                       // 重要度「低」も含める

string Num(MqlCalendarValue &v, int which)
{
   if(which == 0) return v.HasActualValue()   ? DoubleToString(v.GetActualValue(), 3)   : "";
   if(which == 1) return v.HasForecastValue() ? DoubleToString(v.GetForecastValue(), 3) : "";
   if(which == 2) return v.HasPreviousValue() ? DoubleToString(v.GetPreviousValue(), 3) : "";
   return "";
}

void OnStart()
{
   datetime to = TimeTradeServer() + (datetime)DaysAhead * 86400;
   int offset_h = (int)MathRound((double)(TimeTradeServer() - TimeGMT()) / 3600.0);

   int f = FileOpen("calendar.csv.tmp", FILE_WRITE | FILE_CSV | FILE_UNICODE, ',');
   if(f == INVALID_HANDLE) { Alert("ファイル作成失敗"); return; }
   FileWrite(f, "time", "country", "currency", "event", "importance", "actual", "forecast", "previous", "impact", "utc_offset_h");

   string codes[];
   int nc = StringSplit(Countries, ',', codes);
   string msg = "calendar.csv 書き出し結果（" + TimeToString(to, TIME_DATE) + " まで、UTC+" + IntegerToString(offset_h) + "）\n";
   bool failed = false;
   for(int k = 0; k < nc; k++)
   {
      MqlCalendarValue values[];
      ResetLastError();
      int got = CalendarValueHistory(values, StartDate, to, codes[k], NULL);
      if(got <= 0) { msg += codes[k] + ": 取得失敗 " + IntegerToString(GetLastError()) + "\n"; failed = true; continue; }
      int written = 0;
      for(int i = 0; i < got; i++)
      {
         MqlCalendarEvent ev;
         if(!CalendarEventById(values[i].event_id, ev)) continue;
         if(ev.importance == CALENDAR_IMPORTANCE_NONE) continue;
         if(!IncludeLow && ev.importance == CALENDAR_IMPORTANCE_LOW) continue;
         MqlCalendarCountry ct;
         string cur = CalendarCountryById(ev.country_id, ct) ? ct.currency : "";
         string name = ev.name;
         StringReplace(name, ",", " ");                      // 区切りと紛れないように
         FileWrite(f, TimeToString(values[i].time, TIME_DATE | TIME_MINUTES), codes[k], cur, name,
                   EnumToString(ev.importance), Num(values[i], 0), Num(values[i], 1), Num(values[i], 2),
                   EnumToString(values[i].impact_type), IntegerToString(offset_h));
         written++;
      }
      msg += codes[k] + ": " + IntegerToString(written) + "件\n";
   }
   FileClose(f);

   if(failed)
   {
      // 1か国でも取れなければ、前の calendar.csv を残す（欠けたファイルで上書きしない）
      FileDelete("calendar.csv.tmp");
      msg += "取得に失敗した国があるので、calendar.csv は更新していない\n";
   }
   else if(!FileMove("calendar.csv.tmp", 0, "calendar.csv", FILE_REWRITE))
      msg += "calendar.csv への置き換えに失敗 " + IntegerToString(GetLastError()) + "\n";
   Print(msg);
   Alert(msg);
}
