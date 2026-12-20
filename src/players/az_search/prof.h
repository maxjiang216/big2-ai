#ifndef AZ_SEARCH_PROF_H
#define AZ_SEARCH_PROF_H
// Measurement only; does nothing unless the environment variable AZ_PROF is set.
//   AZ_PROF=1        wall-time counters, printed to stderr at exit
//   AZ_PROF=sync     the same, waiting for the GPU after each stage so that GPU time
//                    lands in the stage that caused it (slows the run slightly)
//   AZ_PROF_PC=FILE  also samples where CPU time goes, every 1 ms of process CPU time;
//                    scripts/prof_symbols.py turns FILE into a table
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/syscall.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

namespace az_prof {

struct Counter {
  const char *name;
  std::atomic<long> ns{0}, n{0}, rows{0};
  Counter *next;
  static Counter *&head() { static Counter *h = nullptr; return h; }
  explicit Counter(const char *nm) : name(nm), next(head()) { head() = this; }
};

inline bool on() { static const bool v = std::getenv("AZ_PROF") != nullptr; return v; }
inline bool sync() {
  static const bool v = on() && std::strcmp(std::getenv("AZ_PROF"), "sync") == 0;
  return v;
}
using clk = std::chrono::steady_clock;

struct Timer {
  Counter &c; long rows; clk::time_point t0;
  Timer(Counter &c_, long r = 0) : c(c_), rows(r) { if (on()) t0 = clk::now(); }
  ~Timer() { stop(); }
  bool done = false;
  void stop() {
    if (done || !on()) return;
    done = true;
    c.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count();
    ++c.n; c.rows += rows;
  }
};

constexpr int kMaxPc = 1 << 21;
inline unsigned long *pcs() { static unsigned long *p = new unsigned long[kMaxPc]; return p; }
inline std::atomic<int> &npc() { static std::atomic<int> n{0}; return n; }
inline void on_prof(int, siginfo_t *, void *uc) {
  const int i = npc().fetch_add(1);
  if (i < kMaxPc)
    pcs()[i] = (unsigned long)((ucontext_t *)uc)->uc_mcontext.gregs[REG_RIP];
}
inline void start() {
  if (!std::getenv("AZ_PROF_PC")) return;
  pcs(); npc();
  struct sigaction sa{};
  sa.sa_sigaction = on_prof;
  sa.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGPROF, &sa, nullptr);
  itimerval it{{0, 1000}, {0, 1000}};
  setitimer(ITIMER_PROF, &it, nullptr);
}
inline void report() {
  if (const char *f = std::getenv("AZ_PROF_PC")) {
    itimerval off{{0, 0}, {0, 0}};
    setitimer(ITIMER_PROF, &off, nullptr);
    std::ofstream o(f);
    std::ifstream m("/proc/self/maps");
    o << m.rdbuf() << "---\n";
    const int n = std::min(npc().load(), kMaxPc);
    for (int i = 0; i < n; ++i) o << std::hex << pcs()[i] << "\n";
  }
  if (!on()) return;
  for (Counter *c = Counter::head(); c; c = c->next)
    if (c->n) std::fprintf(stderr, "PROF %-26s %9.2f s  calls %9ld  rows/call %8.1f  us/call %9.1f\n",
                           c->name, c->ns / 1e9, c->n.load(),
                           (double)c->rows / c->n, c->ns / 1e3 / c->n);
}
}  // namespace az_prof
#endif
