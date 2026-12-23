//+------------------------------------------------------------------+
//| I01_ExportCalendar.mq5                                           |
//| MT5の経済カレンダーを calendar.csv に書き出す（読み取りだけ）。  |
//| 売買・注文の関数は使わない。docs/spec_mt5_reader.md 4章。        |
//|                                                                  |
//| 形式は fx-strategy-data の mt5/calendar.csv と同じ（UTF-16）:    |
//|   time,country,currency,event,importance,actual,forecast,        |
//|   previous,impact,utc_offset_h                                   |
//| time はサーバー時間。最後の utc_offset_h 列に、書き出した時点の  |
//| サーバー時間とUTCのずれ（時間）を入れる（Python側が読む）。      |
//| 先の予定（まだ発表されていない指標）も InpDaysAhead 日先まで     |
//| 書き出す。                                                       |
//|                                                                  |
//| 注意: 2026-12-24 時点でPCでのコンパイルと実行は未確認（案）。    |
//+------------------------------------------------------------------+
#property script_show_inputs

input datetime InpFrom      = D'2019.01.01 00:00';   // ここから
input int      InpDaysAhead = 60;                    // 今から何日先の予定まで
input string   InpFile      = "calendar.csv";        // 出力ファイル名
input bool     InpCommon    = true;                  // 共通フォルダ（Terminal\Common\Files）に書く
input string   InpCountries = "US,EU,GB,JP,CN";      // 国コード（元のファイルと同じ5つ）
input bool     InpSkipLow   = true;                  // 重要度が低の指標を除く（元のファイルと同じ）

string ValueText(const long v)
  {
   if(v == LONG_MIN)        // 値が無い
      return "";
   return DoubleToString((double)v / 1000000.0, 3);
  }

void OnStart()
  {
   datetime to = TimeTradeServer() + (datetime)InpDaysAhead * 86400;
   int offset_h = (int)MathRound((double)(TimeTradeServer() - TimeGMT()) / 3600.0);

   string codes[];
   int n_codes = StringSplit(InpCountries, ',', codes);
   if(n_codes <= 0)
     {
      Print("I01_ExportCalendar: 国コードが空");
      return;
     }

   int flags = FILE_WRITE | FILE_TXT | FILE_UNICODE;
   if(InpCommon)
      flags |= FILE_COMMON;
   string tmp = InpFile + ".tmp";
   int h = FileOpen(tmp, flags);
   if(h == INVALID_HANDLE)
     {
      Print("I01_ExportCalendar: ファイルを開けない ", tmp, " エラー ", GetLastError());
      return;
     }
   FileWriteString(h, "time,country,currency,event,importance,actual,forecast,previous,impact,utc_offset_h\n");

   int total = 0;
   for(int c = 0; c < n_codes; c++)
     {
      string code = codes[c];
      StringTrimLeft(code);
      StringTrimRight(code);
      MqlCalendarValue values[];
      ResetLastError();
      int n = CalendarValueHistory(values, InpFrom, to, code);
      if(n < 0)
        {
         Print("I01_ExportCalendar: ", code, " の取得に失敗 エラー ", GetLastError());
         FileClose(h);
         FileDelete(tmp, InpCommon ? FILE_COMMON : 0);
         return;
        }
      for(int i = 0; i < n; i++)
        {
         MqlCalendarEvent ev;
         MqlCalendarCountry co;
         if(!CalendarEventById(values[i].event_id, ev))
            continue;
         if(InpSkipLow && (ev.importance == CALENDAR_IMPORTANCE_NONE || ev.importance == CALENDAR_IMPORTANCE_LOW))
            continue;
         if(!CalendarCountryById(ev.country_id, co))
            continue;
         string name = ev.name;
         StringReplace(name, ",", " ");    // 区切りと紛れないように
         StringReplace(name, "\"", "");
         string line = TimeToString(values[i].time, TIME_DATE | TIME_MINUTES) + "," +
                       co.code + "," + co.currency + "," + name + "," +
                       EnumToString(ev.importance) + "," +
                       ValueText(values[i].actual_value) + "," +
                       ValueText(values[i].forecast_value) + "," +
                       ValueText(values[i].prev_value) + "," +
                       EnumToString(values[i].impact_type) + "," +
                       IntegerToString(offset_h) + "\n";
         FileWriteString(h, line);
         total++;
        }
     }
   FileClose(h);

   // 書き終わってから置き換える（読む側が書きかけのファイルを読まないように）
   int cflag = InpCommon ? FILE_COMMON : 0;
   if(!FileMove(tmp, cflag, InpFile, cflag | FILE_REWRITE))
     {
      Print("I01_ExportCalendar: 置き換えに失敗 エラー ", GetLastError());
      return;
     }
   Print("I01_ExportCalendar: ", total, " 行を書き出した（", InpFile, "、UTC+", offset_h, "、",
         TimeToString(to, TIME_DATE), " まで）");
  }
//+------------------------------------------------------------------+
