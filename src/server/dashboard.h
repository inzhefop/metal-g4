// `metal-g4 serve --dashboard`: full-screen live view of the server in the terminal (alternate screen,
// redrawn 8x per second, orange-on-black theme): current request with a large tok/s readout and progress,
// a tokens-per-second area chart, context / cache / SSD / GPU gauges, session totals, recent requests
// and the log. 24-bit color when COLORTERM / TERM_PROGRAM says so, else xterm-256. `q` or Ctrl-C quits.
#pragma once
#include <atomic>

#include "server/stats.h"

namespace g4 {

// Runs until `stop` is set; sets `stop` itself when the user presses q. Restores the terminal.
void run_dashboard(ServeStats& st, std::atomic<bool>& stop);

}  // namespace g4
