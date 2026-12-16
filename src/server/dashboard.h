// `metal-g4 serve --dashboard`: full-screen live view of the server in the terminal (alternate screen,
// redrawn 4x per second): current request with progress, generation speed over time, context /
// cache / SSD / GPU gauges, session totals, recent requests and the log. `q` or Ctrl-C quits.
#pragma once
#include <atomic>

#include "server/stats.h"

namespace g4 {

// Runs until `stop` is set; sets `stop` itself when the user presses q. Restores the terminal.
void run_dashboard(ServeStats& st, std::atomic<bool>& stop);

}  // namespace g4
