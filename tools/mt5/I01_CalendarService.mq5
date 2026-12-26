//+------------------------------------------------------------------+
//| I01_CalendarService.mq5  (サービス)                                |
//| I01_ExportCalendar.mq5 と同じ書き出しを、MT5が動いているあいだ       |
//| 1日1回くり返す（起動時にも1回）。チャートは要らない。                |
//| 書き出し先は MQL5/Files/calendar.csv。売買・注文の関数は使わない。   |
//| 登録の手順は docs/spec_run_live.md 3章。                           |
//|                                                                  |
//| 書き出しの中身（ExportRange と1年ずつ取る流れ）は、PCで確かめた      |
//| I01_ExportCalendar.mq5 と同じ。違うのは、くり返すことと、            |
//| Alert を出さないこと（エキスパートのログに Print するだけ）。         |
//+------------------------------------------------------------------+
#property service

input string   Countries      = "US,JP,EU,GB,CN";
input datetime StartDate      = D'2019.01.01 00:00';
input int      DaysAhead      = 60;                         // 今から何日先の予定まで出すか
input bool     IncludeLow     = false;                      // 重要度「低」も含める
input int      IntervalHours  = 24;                         // 書き出す間隔（時間）
input int      RetryMinutes   = 10;                         // 失敗したときに、やり直すまでの分

int g_file     = INVALID_HANDLE;
int g_offset_h = 0;

string Num(MqlCalendarValue &v, int which)
{
   if(which == 0) return v.HasActualValue()   ? DoubleToString(v.GetActualValue(), 3)   : "";
   if(which == 1) return v.HasForecastValue() ? DoubleToString(v.GetForecastValue(), 3) : "";
   if(which == 2) return v.HasPreviousValue() ? DoubleToString(v.GetPreviousValue(), 3) : "";
   return "";
}

// from 以上 to 未満の値を書き出す。書いた件数を返す。取得に失敗したら -1。
// 一度に頼む件数が多すぎると、エラーなしで0件が返る。そのときは期間を半分に割って取り直す。
int ExportRange(string code, datetime from, datetime to)
{
   if(from >= to) return 0;
   MqlCalendarValue values[];
   ResetLastError();
   int got = CalendarValueHistory(values, from, to - 1, code, NULL);
   int err = GetLastError();
   if(got <= 0)
   {
      if(to - from > 30 * 86400)
      {
         datetime mid = from + (to - from) / 2;
         int a = ExportRange(code, from, mid);
         if(a < 0) return -1;
         int b = ExportRange(code, mid, to);
         if(b < 0) return -1;
         return a + b;
      }
      return (got < 0 || err != 0) ? -1 : 0;                 // 30日以下で0件は「予定なし」とみなす
   }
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
      StringReplace(name, ",", " ");                         // 区切りと紛れないように
      FileWrite(g_file, TimeToString(values[i].time, TIME_DATE | TIME_MINUTES), code, cur, name,
                EnumToString(ev.importance), Num(values[i], 0), Num(values[i], 1), Num(values[i], 2),
                EnumToString(values[i].impact_type), IntegerToString(g_offset_h));
      written++;
   }
   return written;
}

// 1回書き出す。calendar.csv を置き換えられたら true。
bool ExportOnce()
{
   datetime to = TimeTradeServer() + (datetime)DaysAhead * 86400;
   g_offset_h = (int)MathRound((double)(TimeTradeServer() - TimeGMT()) / 3600.0);

   g_file = FileOpen("calendar.csv.tmp", FILE_WRITE | FILE_CSV | FILE_UNICODE, ',');
   if(g_file == INVALID_HANDLE) { Print("I01_CalendarService: ファイル作成失敗 ", GetLastError()); return false; }
   FileWrite(g_file, "time", "country", "currency", "event", "importance", "actual", "forecast", "previous", "impact", "utc_offset_h");

   string codes[];
   int nc = StringSplit(Countries, ',', codes);
   string msg = "calendar.csv 書き出し結果（" + TimeToString(to, TIME_DATE) + " まで、UTC+" + IntegerToString(g_offset_h) + "） ";
   bool failed = false;
   for(int k = 0; k < nc; k++)
   {
      int written = 0;
      bool bad = false;
      datetime a = StartDate;
      while(a < to && !bad)                                  // 1年ずつ
      {
         MqlDateTime d;
         TimeToStruct(a, d);
         d.year++; d.mon = 1; d.day = 1; d.hour = 0; d.min = 0; d.sec = 0;
         datetime b = StructToTime(d);
         if(b > to) b = to;
         int n = ExportRange(codes[k], a, b);
         if(n < 0) bad = true; else written += n;
         a = b;
      }
      if(bad || written == 0) { msg += codes[k] + ": 取得失敗 " + IntegerToString(GetLastError()) + " "; failed = true; continue; }
      msg += codes[k] + ": " + IntegerToString(written) + "件 ";
   }
   FileClose(g_file);

   bool ok = false;
   if(failed)
   {
      // 1か国でも取れなければ、前の calendar.csv を残す（欠けたファイルで上書きしない）
      FileDelete("calendar.csv.tmp");
      msg += "取得に失敗した国があるので、calendar.csv は更新していない";
   }
   else if(!FileMove("calendar.csv.tmp", 0, "calendar.csv", FILE_REWRITE))
      msg += "calendar.csv への置き換えに失敗 " + IntegerToString(GetLastError());
   else
      ok = true;
   Print("I01_CalendarService: ", msg);
   return ok;
}

// 止められるまで sec 秒待つ。止められたら false。
bool WaitSeconds(int sec)
{
   for(int i = 0; i < sec && !IsStopped(); i++) Sleep(1000);
   return !IsStopped();
}

void OnStart()
{
   while(!IsStopped())
   {
      // サーバーにつながるまで待つ（起動直後は、サーバー時刻もカレンダーもまだ古い）
      if(!TerminalInfoInteger(TERMINAL_CONNECTED)) { if(!WaitSeconds(30)) break; continue; }
      bool ok = ExportOnce();
      if(!WaitSeconds(ok ? IntervalHours * 3600 : RetryMinutes * 60)) break;
   }
}
