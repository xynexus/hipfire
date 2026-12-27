# heatguard: giving memory back instead of being killed

On a unified-memory host (Strix Halo: CPU and GPU share 124 GB, and GPU
allocations come out of system RAM as GTT) hipfire's models, KV and prefix
checkpoints compete with everything else on the machine. A watchdog script used
to `kill -9` the daemon when `MemAvailable` fell below 16 GiB, which lost every
in-flight request and every resident model at once. heatguard, the host's root
guard daemon, now publishes a memory level next to its thermal level, and
`hipfire serve` answers it by releasing memory itself, cheapest first.

## Where it lives

`crates/hipfire-server/src/heatguard.rs`. The server owns workload policy and
dispatch ([continuous-orchestrator.md](./continuous-orchestrator.md)), so the
policy is there; the daemon owns model and session state, and the server
releases it through the daemon ops that already exist (`release_sessions`,
`unload_worker`). The daemon is unchanged.

## Listening

heatguard CONTRACT v2: `/run/heatguard/state.json` (rewritten atomically every
250 ms) and `/run/heatguard/events.sock` (the current snapshot on connect, then
one line per state change; each line is the state.json object with a `kind`).

- The socket is preferred. Its events are taken as current whatever their
  `updated`, because it speaks only on change; after 5 s of silence state.json is
  read to confirm heatguard is alive rather than wedged.
- With the socket down the listener polls state.json every second and
  reconnects with backoff (1 s doubling to 30 s).
- A snapshot that is missing, older than 5 s, `"state": "stopped"`, unparseable,
  or of a schema version other than 1 or 2 carries no information: **no
  pressure**. heatguard, not hipfire, keeps the machine safe.
- The levels are atomics; no request ever waits on the listener.

## Memory levels

Each level does everything the levels below it do.

| level | hipfire does | mechanism |
|---|---|---|
| 1 TIGHT | Releases every prefix checkpoint and mints none until the level falls. | The batch runner drains its `PrefixIndex` and sends `release_sessions` per worker. |
| 2 LOW | Unloads idle **parked** workers, least recently used first, keeping the most recently used one. Refuses any load that would add memory. Starts no training and no deferred job. | `unload_worker` with the engine held; `ensure_model_loaded` answers **503** with `Retry-After` and code `memory_pressure`; the scheduler holds `Training`. |
| 3 CRITICAL | Unloads every worker not serving a request, the most recent one included. | `unload_worker`. |

Never released, at any level: a worker with a decode cycle running, a parked
(preempted) batch, or a request queued for it. Those requests finish on the
memory they hold. While memory stays LOW or worse the releaser looks again every
10 s for workers that have gone idle.

The refusal covers every route that loads: blocking chat, Responses and
embeddings return the 503 from `ensure_model_loaded`; the streaming chat and
Responses routes check before committing to a `200`. A model that is already
resident keeps serving.

## Reserving before a load

Loading a large model stalls tasks on reclaim for a few seconds, and memory
PSI full passes 30 % with plenty of memory free: heatguard used to read that as
CRITICAL, so hipfire unloaded the model it had just loaded and refused to reload
it for about 25 s. Before a load that adds memory, and after the residency
plan's evictions (so a model swap counts the memory it frees), `ensure_model_loaded`
asks heatguard on `/run/heatguard/requests.sock` for what the plan says the load
adds: the file size for a full load, the module budget for a paged one, capped
at the VRAM budget (so a paged model larger than RAM can load) (heatguard
CONTRACT.md, "Reserving memory before a load").

- **Granted:** heatguard ignores its PSI triggers while the reservation is held;
  its MemAvailable floors still apply. hipfire holds it through the load, then
  shrinks it to 1 byte (MemAvailable already counts the model, and the next load
  must not pay for it twice) and holds that 60 s more: PSI avg10 lags, and a MoE model's expert warm-up keeps faulting
  for ~35 s after the load returns. heatguard caps a reservation at 120 s from
  its grant; the shrink restarts it. A resident model reloading with a larger
  `max_seq` reserves 1 byte, just to mute the burst. That reload is therefore
  refused when heatguard would refuse any reservation (LOW, or under 20 GiB
  available), where before it went ahead.
- **Refused for size:** hipfire asks again for 1 byte, so a size refusal isn't
  enforced; loads are refused only when memory really is short, as before
  reservations, and the token reservation still mutes the PSI burst. On halo a
  size refusal turned away an ordinary swap between two patched 35B variants
  with 78 GiB free. The estimate itself is close for a warmed Qwen4-35B-A3B
  (a 57 GiB file; 50.8 GiB of GTT once expert warm-up finishes, ~19 GiB just
  after the load returns), so the refusal wasn't absurd, but the residency
  planner keeps or evicts workers in ways the estimate can't see. Sizes can be
  enforced once they come from each model's measured footprint.
- **Refused even at 1 byte** (LOW, or under heatguard's 20 GiB floor): the
  request gets the same 503 (`memory_pressure`) as a LOW refusal, with
  heatguard's reason, and it counts in `loads_refused`.
- **No socket or no answer within 2 s** (an older heatguard, or one that is
  wedged): the load goes ahead as before.

KV and sidecars aren't in the estimate; they ride on heatguard's 20 GiB floor.
Diffusion loads don't reserve yet.

## Thermal levels

| level | held in the scheduler | also |
|---|---|---|
| 1 warm | priority bands >= 128, `Training` | |
| 2 hot or worse | the above and `ImageGeneration` | no deferred job starts |

Held work waits in the queue (`ContinuousWorkScheduler::set_hold`); running
work continues.

## What `/health` shows

`heatguard`: `enabled`, `source` (`socket`, `state.json`, or `none`),
`thermal_level`, `memory_level`, `memory_state`, heatguard's
`mem_available_mib` and `gtt_used_mib`, `loads_refused`, `releases`, and
`last_release`: the action (`drop_prefix_checkpoints` or `unload_worker`), what
it released, and `MemAvailable` and GTT used (MiB) measured before and after.
Each release is also logged at `warn`.

## Configuration

`heatguard = "auto"` (default) follows heatguard whenever it publishes; with no
`/run/heatguard` it simply sees no pressure. `heatguard = "off"` or
`HIPFIRE_HEATGUARD=off` disables it.

## Costs and limits

- An unloaded model costs a reload (tens of seconds for a large model) on its
  next request after memory recovers; until then that request gets the 503.
- A dropped prefix checkpoint costs a re-prefill of its prefix.
- Taking the engine to unload makes a running batch park at its next quantum;
  the batch resumes right after.
- Not released yet: the daemon GPU pool's cache of freed small buffers (at most
  `HIPFIRE_POOL_CACHE_MAX_MB`, 4 GiB; buffers over 256 MiB are never cached),
  idle diffusion pipelines, and stored Responses contexts (small host memory,
  and dropping them breaks `previous_response_id`).
- A request that resolved its model just before an unload (between the fast
  path and enqueueing, or a non-batched request before it takes the engine) can
  still fail and must be retried; the same window exists for residency
  evictions.
