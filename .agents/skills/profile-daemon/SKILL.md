---
name: profile-daemon
description: Kernel-trace hipfire daemon-side GPU work (serving, calibration, KLD) with rocprofv3 — the stdin-JSON recipe that works, and the three routes (attach, hipfire eval, --listen) that do not.
---

# Profiling the daemon with rocprofv3

To get a kernel trace of daemon-side work (serving, calibration, KLD), drive
the daemon over its **stdin JSON protocol** so it is the profiler's own child
and exits at EOF:

```sh
cat > /tmp/req.jsonl <<'EOF'
{"type":"load","model":"/path/model.hfq","params":{"max_seq":4096}}
{"type":"kld_eval","mode":"build_ref","corpus":"/path/slice.txt","ref_path":"/tmp/x.kldref.hfq","n_ctx":2048,"max_chunks":1}
{"type":"unload"}
EOF
rocprofv3 --kernel-trace --stats -d /tmp/prof -o run \
  -- ./target/release/hipfire-daemon < /tmp/req.jsonl
```

Results land in `/tmp/prof/run_results.db` (SQLite; the `top_kernels` view has
name/total_calls/total_duration/average/percentage). The three routes that do
NOT work, so nobody re-derives them:

- `rocprofv3 --attach <pid>` fails with `PTRACE_SEIZE ... Operation not
  permitted`: `/proc/sys/kernel/yama/ptrace_scope` is `1`, so only descendants
  of the profiler can be traced.
- Profiling `hipfire eval` does not capture anything — the GPU work happens in
  the daemon it spawns, and rocprofv3 does not follow that child.
- Starting the daemon separately with `--listen` and pointing an eval at it
  fails too: `hipfire eval` refuses to reuse a running daemon (`FATAL: hipfire
  daemon already running`).
