#!/usr/bin/env python3
"""One CSV row per second: temperatures, clocks, throttling, memory, paging, core load. Reads /proc and /sys only.
telemetry.py RUN_DIR (started by bench.py). SPDX-License-Identifier: Apache-2.0"""
import glob, os, sys, time
out = sys.argv[1]; os.sched_setaffinity(0, range(6))
rd = lambda p, d="": open(p).read() if os.path.exists(p) else d
def cooling(name): return next(p for p in glob.glob("/sys/class/thermal/cooling_device*") if rd(p + "/type").strip() == name)
Z = [(rd(z + "/type").strip().replace("_thermal_zone", ""), z + "/temp") for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*"))]
A76, A55, FAN = cooling("cpufreq-cpu6"), cooling("cpufreq-cpu0"), cooling("pwm-fan")
F6, F0 = "/sys/devices/system/cpu/cpufreq/policy6", "/sys/devices/system/cpu/cpufreq/policy0"
def kv(text): return {a[0].rstrip(":"): int(a[1]) for a in (l.split() for l in text.splitlines()) if len(a) > 1 and a[1].lstrip("-").isdigit()}
def capped(p): return sum(v for k, v in kv(rd(p + "/stats/time_in_state_ms")).items() if k != "state0")
def cpus():
    r = []
    for l in rd("/proc/stat").splitlines():
        if l.startswith("cpu") and l[3].isdigit(): v = list(map(int, l.split()[1:9])); r.append((sum(v), v[3] + v[4]))
    return r
cols = (["mono", "wall"] + ["T_" + n for n, _ in Z] + ["a76_khz", "a55_khz", "a76_residency_10ms", "a76_max_10ms", "a76_cap_state", "a76_cap_transitions", "a76_capped_ms",
        "a55_cap_state", "a55_capped_ms", "fan_state", "engine_pid", "rss_kb", "rss_anon_kb", "rss_file_kb", "hwm_kb", "engine_swap_kb", "engine_majflt", "engine_cpu_ticks",
        "mem_available_kb", "swap_used_kb", "pswpin", "pswpout", "pgmajfault"] + [f"cpu{i}_pct" for i in range(8)])
f = open(out + "/telemetry.csv", "w"); f.write(",".join(cols) + "\n"); prev = cpus(); nxt = time.monotonic(); n = 0
while not os.path.exists(out + "/TELEMETRY_STOP"):
    nxt += 1; time.sleep(max(0, nxt - time.monotonic())); now = cpus()
    use = [round(100 * (1 - (b[1] - a[1]) / max(1, b[0] - a[0])), 1) for a, b in zip(prev, now)]; prev = now
    pid = rd(out + "/engine.pid").strip() or "0"; s = kv(rd(f"/proc/{pid}/status")) if pid != "0" else {}
    try: st = rd(f"/proc/{pid}/stat").rsplit(")", 1)[1].split(); maj, ticks = int(st[9]), int(st[11]) + int(st[12])
    except (IndexError, ValueError): maj = ticks = 0
    m, v, r = kv(rd("/proc/meminfo")), kv(rd("/proc/vmstat")), kv(rd(F6 + "/stats/time_in_state"))
    row = [f"{time.monotonic():.3f}", f"{time.time():.3f}"] + [int(rd(p)) / 1000 for _, p in Z] + [rd(F6 + "/scaling_cur_freq").strip(), rd(F0 + "/scaling_cur_freq").strip(), sum(r.values()), r.get("2002000", 0),
           rd(A76 + "/cur_state").strip(), rd(A76 + "/stats/total_trans").strip(), capped(A76), rd(A55 + "/cur_state").strip(), capped(A55), rd(FAN + "/cur_state").strip(),
           pid, s.get("VmRSS", 0), s.get("RssAnon", 0), s.get("RssFile", 0), s.get("VmHWM", 0), s.get("VmSwap", 0), maj, ticks,
           m["MemAvailable"], m["SwapTotal"] - m["SwapFree"], v["pswpin"], v["pswpout"], v["pgmajfault"]] + use
    f.write(",".join(map(str, row)) + "\n"); f.flush(); n += 1
    if n % 5 == 0: os.fsync(f.fileno())
