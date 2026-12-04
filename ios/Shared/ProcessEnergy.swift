#if KB_DEV
import Darwin
import Foundation

/// The process's own energy and CPU counters, for the Debug build's typing log and the app's energy test
/// (App/EnergyTest.swift). Each counts from the start of the process, so the energy of a stretch of time is the
/// difference of two readings in one process.
/// - "e_mj": the energy that iOS's power model gives the process (task_info TASK_POWER_INFO_V2, task_energy, in nJ).
///   It is 0 if iOS does not fill the counter.
/// - "cpu_ms": the user and system time of all its threads (getrusage).
/// - "p_ms": the time its threads ran on performance cores (task_ptime, in Mach time units).
enum ProcessEnergy {
    struct Reading {
        var nj: UInt64 = 0
        var cpuUs: UInt64 = 0
        var pNs: UInt64 = 0
    }

    private static let timebase: (numer: UInt64, denom: UInt64) = {
        var tb = mach_timebase_info_data_t()
        mach_timebase_info(&tb)
        return (UInt64(tb.numer), UInt64(max(tb.denom, 1)))
    }()

    static func read() -> Reading {
        var out = Reading()
        var info = task_power_info_v2()
        var n = mach_msg_type_number_t(MemoryLayout<task_power_info_v2>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) {
                task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &n)
            }
        }
        if kr == KERN_SUCCESS {
            out.nj = info.task_energy
            out.pNs = info.task_ptime * timebase.numer / timebase.denom
        }
        var ru = rusage()
        if getrusage(RUSAGE_SELF, &ru) == 0 {
            let us = (Int64(ru.ru_utime.tv_sec) + Int64(ru.ru_stime.tv_sec)) * 1_000_000
                + Int64(ru.ru_utime.tv_usec) + Int64(ru.ru_stime.tv_usec)
            out.cpuUs = UInt64(max(0, us))
        }
        return out
    }

    /// The reading as fields of a log record.
    static func fields() -> [String: Any] {
        let r = read()
        return ["e_mj": Double(r.nj / 10_000) / 100, "cpu_ms": Double(r.cpuUs / 100) / 10, "p_ms": Double(r.pNs / 100_000) / 10]
    }
}
#endif
