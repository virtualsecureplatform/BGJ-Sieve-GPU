#ifndef BGJ_OPERATION_TIMING_H
#define BGJ_OPERATION_TIMING_H
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>

// Opt-in wall timers include worker completion as defined by the called operation.
// These are host wall times, not CUDA kernel event times. Block counters are
// process-wide and may include asynchronous work from neighbouring operations.
class hd_operation_timer {
    bool enabled;
    const char *operation, *direction;
    long csd, left, right;
    std::chrono::steady_clock::time_point start;
    struct rusage before{};
public:
    hd_operation_timer(const char *op, long dim, long l=-1, long r=-1,
                       const char *dir="context")
        : enabled(false), operation(op), direction(dir), csd(dim), left(l), right(r) {
        const char *value = std::getenv("HD_OPERATION_TIMING");
        enabled = value && std::atoi(value);
        if (enabled) { getrusage(RUSAGE_SELF, &before); start=std::chrono::steady_clock::now(); }
    }
    ~hd_operation_timer() {
        if (!enabled) return;
        const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        struct rusage after{}; getrusage(RUSAGE_SELF, &after);
        std::fprintf(stdout, "[BKZ-TIMING] {\"operation\":\"%s\",\"direction\":\"%s\","
            "\"csd\":%ld,\"left\":%ld,\"right\":%ld,\"seconds\":%.9f,"
            "\"read_blocks\":%ld,\"write_blocks\":%ld}\n", operation,direction,csd,left,right,
            seconds,after.ru_inblock-before.ru_inblock,after.ru_oublock-before.ru_oublock);
        std::fflush(stdout);
    }
};

template<class F> auto hd_timed(const char *op, long csd, long left, long right,
                               const char *direction, F fn) -> decltype(fn()) {
    hd_operation_timer timer(op,csd,left,right,direction);
    return fn();
}
#endif
