// Two points in the launch of the keyboard's process, in seconds on the clock of CACurrentMediaTime, or 0 before
// the point is reached. Launch.c records them. The Debug build's log compares them with the start of the process and
// the start of the controller, to show where a cold start spends its time.
#pragma once

/// When the keyboard's binary ran its first initializer: iOS has started the process, and dyld has loaded it.
double kb_launch_ctor(void);
/// When the main thread ran its first task: the static initializers and the extension's own setup are done.
double kb_launch_loop(void);
