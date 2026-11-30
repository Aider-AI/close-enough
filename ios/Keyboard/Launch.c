// Records two points in the launch of the keyboard's process (Launch.h). The code is in both builds: it costs two
// clock reads and one task on the main queue. Only the Debug build reads the values.
#include "Launch.h"

#include <dispatch/dispatch.h>
#include <time.h>

static double launch_ctor, launch_loop;

// CLOCK_UPTIME_RAW is mach_absolute_time, the clock of CACurrentMediaTime and of the touches' times.
static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

static void mark_loop(void *unused) {
    (void)unused;
    launch_loop = now();
}

// dyld runs this with the binary's other initializers, before the extension's main function. The task on the main
// queue runs when the main thread starts to serve its queue.
__attribute__((constructor)) static void mark_ctor(void) {
    launch_ctor = now();
    dispatch_async_f(dispatch_get_main_queue(), NULL, mark_loop);
}

double kb_launch_ctor(void) { return launch_ctor; }
double kb_launch_loop(void) { return launch_loop; }
