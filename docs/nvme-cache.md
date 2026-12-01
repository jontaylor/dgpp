# The NVMe cold tier

The prefix cache keeps a prompt's computed state in a snapshot arena on the
GPU, so a later request with the same prefix attaches to it instead of
recomputing it. The arena is small, and a few large documents push one
another out. The cold tier gives evicted entries a second home on each
node's local NVMe and brings one back before a request that matches it
prefills. It extends how much history a deployment remembers, not how much
context a request may use: a restored prefix still has to fit the KV pool.

Enable it with a top-level `nvme_cache` block in the deployment:

```json
"nvme_cache": {
  "enabled": true,
  "path": "~/dgpp/nvme-cache",
  "capacity_gib": 64
}
```

The [configuration reference](configuration.md#nvme-cache) lists every key.
Every long-context template in `deploy/` carries the block, off.

## Host memory after index adoption

Each rank stores one copy of each distinct 128-token block in its host prefix
index. A snapshot holds 32-bit references to those blocks. A short final
block keeps its exact length. Matching compares token IDs, and the hot cache,
disk index and in-flight spill can share ownership of the same snapshot IDs.
Eviction frees a block when its last owner goes away. Persistent indexes
use the same block boundaries on disk and preserve all 64 bits of each ID.

During startup DGPP rebuilds the shared token table and checks each record
against the rank’s page checksums. After rank reconciliation it transfers the
surviving entries to the scheduler and releases the startup buffers. On glibc
it then calls `malloc_trim(0)` once before serving. The startup log reports
the unique block count, process RSS and available host RAM across the trim.

Set `DGPP_PREFIX_HEAP_TRIM=1` to also trim during serving, at an index write
after at least 256 MiB of token blocks and block-reference storage have been
freed, with a 30-second minimum interval. This optional trim is synchronous
and logs its duration. Reclaimed resident bytes depend on page size and heap
fragmentation.

## Storage placement and containers

Startup and `--memory-plan` report the absolute resolved cache directory,
the existing directory probed, the containing mountpoint and the filesystem
type on each rank. Before creating the directory or allocating a slab, the
preflight checks placement, writability and capacity. A missing cache
directory is checked through its nearest existing ancestor. `--memory-plan`
does not create directories or probe files, and does not test direct I/O;
the slab opener checks that separately during normal startup.

In a container, `nvme_cache.path` is a path **inside the container**. Mount
the intended host storage there. Without that mount, cache files can consume
the container's writable layer and disappear when the container is removed,
even if restarting the same container preserved them. For example, after
creating `/mnt/local-nvme/dgpp-cache` on the intended host filesystem and
giving the container's serving user write access, add this to `docker run`:

```sh
--mount type=bind,src=/mnt/local-nvme/dgpp-cache,dst=/var/lib/dgpp-cache
```

Set the deployment's cache block to:

```json
"nvme_cache": {
  "enabled": true,
  "path": "/var/lib/dgpp-cache",
  "required_mount": "/var/lib/dgpp-cache",
  "capacity_gib": 64
}
```

Docker's `--mount` rejects a missing host source by default; `-v` can create
it on the fallback filesystem. See [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/).
A named Docker volume also works if its actual host backing is appropriate;
the volume name alone does not establish local NVMe storage. Configure the
mount on every rank's node and keep the same mount when replacing containers.
Cache adoption still requires a compatible [binding](#across-restarts).

`required_mount` is optional. When set, it names the exact containing
mountpoint after resolving existing symlinks. A cache subdirectory under
that mount is allowed. An ordinary directory at the expected mountpoint,
a symlink escaping it, or a nested mount with a different identity is
refused. Bind mounts are recognized even when their device number matches
the parent filesystem. An unavailable mount identity also refuses an explicit
assertion. Without an assertion, unavailable mount metadata is reported as a
warning; filesystem checks still run. Placement policy is local to each rank
and does not change the cache binding or numerical settings shared by rank 0.

Known RAM-backed filesystems (tmpfs, ramfs and hugetlbfs) are refused by
default, even on kernels that accept `O_DIRECT` there. The existing
`allow_buffered` option permits them for tests and experiments, with a warning.
OverlayFS, aufs and fuse-overlayfs produce a warning rather than a default
refusal: they can indicate a container writable layer but do not prove one.
Neither filesystem detection nor a mount assertion proves physical NVMe
backing, persistence, or that a host-side disk mount is present behind a bind
mount. Check the host storage too. Filesystems layered over RAM devices or
other hidden backing are outside this check's detection guarantees.

The slab opener rechecks placement before opening the cache and checks the
opened descriptor before truncation or preallocation. Placement refusals
preserve existing local cache files. This is a startup check, not a monitor
for mount changes during serving or a transaction across ranks.

## Shared storage and live request parking

On TP2 the streaming MXFP4 deployment uses
`/mnt/models/prefix-cache/deepseek-ai/DeepSeek-V4.1-Flash-1017/{hostname}`.
Each rank expands the hostname before checking the mount and opens its own
binding directory there. The default settings require direct I/O. Capacity is per rank. Two 64 GiB slabs
consume up to 128 GiB per binding on a shared filesystem. Startup requests native
preallocation. Filesystems without that operation use a sparse slab whose
allocated size grows as pages are written. A capacity error during a native
allocation fails startup. On a sparse slab, a later write can run out of space.
Adjacent pages in
a staging slice transfer together and retain individual checksums.

Each slab has one owning host and service account. Use a hostname-specific
directory on shared storage, and run manual and managed launches for that
slab under the same account and local runtime namespace. DGPP acquires an
exclusive local lock before inspecting the cache index and holds it through
shutdown cleanup. The startup log gives the PID file. Its boot-local directory is
`/dev/shm/dgpp-<uid>/`, also exposed as `/run/user/<uid>/dgpp/` when
that runtime name is available. Its name derives from the canonical slab path, so
different ports and symlink aliases on the same host share the lock.
After a crash the kernel releases the lock and the next owner overwrites the
old PID. Leave the PID file in place. When upgrading from NAS slab locking,
stop every old writer for that cache before starting the new build.

With `engine.admission: "park"` on eager DeepSeek V4.1, admission reserves
the prompt plus a growth window, capped by the requested output budget.
A decoder that needs more KV first reclaims evictable prefix state. Under
pressure the scheduler can spill its committed KV blocks, including a
partial last block, to private pages in the slab. Both ranks acknowledge
the transfer before the scheduler releases the live block tables. The
slot retains the pending token, sampling and grammar state, draft state,
rings and compressor tails. Other runnable slots continue. New arrivals
wait while a suspension is outstanding. Resuming reserves a window, reads
the pages into the new table and waits for both ranks before decoding.

Reusable conversation prefixes survive a compatible service restart.
A suspended live stream needs the same running processes and client
connection. Configure SSE pings and allow idle streams through the proxy.
Pressure, client cancellation and a storage failure have separate outcomes.
When a write fails the original KV stays resident. An unrecoverable storage
failure is reported to the affected client as `kv_storage_error`.
The scheduler metrics expose `parked`, `parks_completed` and
`resumes_completed`. The NAS and local slabs use the same
[per-thread and boundary priorities](prefix-cache.md#which-snapshots-survive-pressure)
as the memory arena. Private parked pages stay allocated until resume or retirement.

## What it keeps and what it pays

An entry on disk is complete: the snapshot blob with the recurrent, ring and
draft state, and every KV block the snapshot pins. Nothing is recomputed on
the way back, and a restored entry answers bitwise like the in-memory hit.
Blocks a document shares with the questions attached to it are stored once.

Per rank at the checked-in recipes a token costs 12 to 14 KiB of slab, so a
260K-token entry takes about 3 GiB and a Spark's NVMe writes or reads it in
about a second. Measured against the cold prefill of the same document:

| World | Document | Cold prefill | Entry from disk |
|---|---:|---:|---:|
| GLM-5.3-Flash, four nodes | 25K tokens | 15 s | 340 MiB in about 120 ms |
| DeepSeek-V4.1-Flash, four nodes | 23K tokens | 9 s | 27 MiB in about 40 ms |
| Qwen3.8-27B with the DFlash2 drafter, one Spark | 31K tokens | 16 s | 1.75 GiB in about 0.5 s |

## How entries move

Every snapshot a prefill or a finished answer leaves is spilled as soon as it
is taken, if it is at least `min_tokens` long. The scheduler decides spills
and restores. The engine moves the bytes in slices of `chunk_mib`, two per
scheduler tick, enqueued on the model stream between decode steps so the
tier never competes with the fabric's collectives, while a file worker moves
each slice to or from the slab with direct I/O. Between requests a spill runs
at the NVMe's rate. Beside a long prefill it paces at the prefill's ticks,
and a decode in flight does not slow measurably at any slice size.

Disk eviction follows the [snapshot priority order](prefix-cache.md#which-snapshots-survive-pressure)
within `capacity_gib`. A spill that cannot fit after reclaiming eligible
entries is skipped. A memory entry stays attachable while its copy is written,
an entry being written or read is never evicted, and at most `max_ops`
operations are in flight.

Cancellation can retain an existing committed answer snapshot in memory,
but does not start a new spill for it. Its blocks remain evictable when
live requests need capacity; a disk write would pin them until completion.
Earlier prefill entries retain their ordinary disk-cache behavior.

A restore starts when a queued request's deepest usable state is on disk. It
reads into fresh pool blocks and a free arena slot, then the request attaches
and prefills only its suffix. One restore runs at a time, and a second
request wanting the same entry waits on it. If every arena slot is busy with
a spill, the request waits for a commit to free one rather than prefilling
cold.

## One decision on every rank

Each rank holds its own shard of the state, but the index of what is on disk
is scheduler state, identical everywhere. Spills and restores start as
decisions, and their outcomes are journaled: each rank reports a finished
operation to rank 0, and rank 0 journals the world's verdict once every rank
has reported, successful only when all succeeded. Every page carries a
checksum. A short read, a device error or a checksum mismatch on any rank is
the same cold miss on every rank, and the request prefills without the
entry. The operation-stream digest the journal checks every tick covers
these decisions.

## Across restarts

With `persist` (the default) the slab outlives the process. Its index and
checksums live beside it under a directory named by the automatic binding:
the build version (including its commit), the checkpoint path, the effective
settings and the slab geometry. By default, a build or settings change
therefore starts fresh. The previous binding's files remain on disk.

To keep using an existing cache across upgrades, set `nvme_cache.reuse_binding`
to its 16-character binding from the previous startup log (`binding ...`) or
its directory name under `nvme_cache.path`:

```json
"nvme_cache": {
  "enabled": true,
  "path": "~/dgpp/nvme-cache",
  "capacity_gib": 64,
  "persist": true,
  "reuse_binding": "0123456789abcdef"
}
```

Replace the example binding with the one belonging to this deployment and
keep its existing capacity. The server selects that directory and its stored
binding directly and preserves its identity during index-format upgrades. Keep this setting on subsequent upgrades. Remove
it to return to automatic selection. Rank 0 sends the selection to every
rank; that binding must exist on each node under its local cache path.

Explicit reuse overrides the automatic build, checkpoint-path and settings
identity. It is the operator's assertion that the same model artifacts and
cached-state interpretation remain compatible. The old index does not store
the original inputs to its binding, so matching byte counts cannot establish
that assertion. Changes to weights, RoPE, quantization, tensor-parallel layout
or state layout can make a cache incompatible even at the same size.

Explicit reuse still requires a valid binding, compatible geometry and a
readable index on each rank. The read-only preflight, also used by
`--memory-plan`, checks the selected files, index envelope and record geometry.

A crash can leave a published index pointing to a page that a newer spill
reused. The replacement page and its new checksum can agree even though the
old snapshot now points at someone else’s state. Before admitting requests,
each rank compares the page checksums recorded at commit (one digest per
entry) with the current rank-local checksum table. It drops stale entries.
The tier reads and verifies actual KV and snapshot payloads when a request
restores the prefix.

At the warm handshake, matching validated indexes can be adopted immediately.
If compatible ranks have different entries, rank 0 proposes its entries in
index order. Each fingerprint covers the serialized record (including its
page mapping and retention metadata) and the verified token IDs. Every rank
must have the entry. Each rank writes the common index with its own KV shard
digests and keeps its slab. For example, if one rank persisted one additional
snapshot before a crash, startup drops that snapshot and retains the common
ones. If the intersection is empty, serving starts with an empty prefix index.
A missing or incompatible candidate still refuses explicit reuse; automatic
selection can start a fresh slab in that case. Adopted entries
keep their pins, boundary class and thread submission order. Within a class
their LRU stamps precede new activity. Indexes written before semantic
retention keep their pins and acquire new priorities as matching requests
arrive. Adopted snapshots restore
exactly as before. One world holds a slab, and a second process under the
same binding is refused at startup.

### Token IDs on disk and migration

The `DGPPNVM3` index stores each distinct 128-token block once per rank.
Each snapshot records an ordered list of dictionary references and its
lookup hash. A final short block records its length. The same file carries
the KV page maps, snapshot metadata and rank-local digests. The file worker
compresses the page maps and token directory in bounded Zstandard frames,
adds a SHA-256 checksum, syncs a temporary sibling file and renames it into
place. Only complete publications become visible. An interrupted update can
leave a previous generation, which the startup checks above can reconcile.

On the first start from `DGPPNVM2`, DGPP reads and checks the legacy token-ID
runs, then publishes the new format after rank agreement. Existing entries
retain their page reservations until eviction. Subsequent starts recover the
IDs entirely from the index. New paged snapshots write the IDs only to the
index. Families with blob-only snapshots retain a logical slab allowance for
the token directory. The KV representation and payload checksums stay the same.

On a frozen rank with 4,021 prefixes and 57,489 distinct token blocks, the
legacy layout required 8.68 GiB of padded token-ID reads per adoption. The
new index occupied 12.50 MiB (formerly 67.71 MiB), plus the separate
1.94 MiB checksum table. Explicit reuse also reads the index during preflight.
An offline restore retained all entries with zero slab reads. Each subsequent
publication rewrites the compressed index; overlapping updates can coalesce.

Upgrade all ranks together. A V2-only executable cannot explicitly reuse a
V3 index. For rollback that retains warm prefixes, take a consistent copy of
each stopped rank’s index, checksum table and slab before migrating. Restore
that generation together or use a fresh binding for the older executable.

## Pins

A request's `prompt_cache_key` pins the entries it creates or attaches to,
in memory and on disk. Within the same retention class, unpinned entries give way first. Pins protect while the
pinned entries hold at most `engine.prefix_pin_max_pct` of the arena's slots
and of the slab's pages. Past that share least-recently-used order applies within the class, so one client's keys cannot push everyone else out. The key never
changes matching, which stays by exact token prefix.

## Bounds and failure modes

- A filesystem that refuses direct I/O is refused at startup unless
  `allow_buffered` says otherwise, because buffered writes grow the page
  cache into memory the model plans on.
- An operation that makes no progress for `op_timeout_s` fails. A request
  waiting on that restore prefills cold, and the buffer the stuck call holds
  returns when the call does. While the file worker is inside a stuck call,
  a new restore is refused at once and its request prefills cold, and a
  queued spill fails at once with its entry still in memory.
- Startup names any other binding's slabs it finds in the directory, with
  their size. They belong to no running world and can be removed.

## Sizing, metrics and tuning

`capacity_gib` must hold one entry at the request context limit plus its
snapshot blob, and must fit the filesystem's free space beside
`reserve_gib`. Startup checks both on every rank, and `dgpp-serve
--memory-plan` runs the same check. The staging buffers, four times
`chunk_mib` plus 8 MiB, are part of the memory plan.

`/v1/metrics` reports `nvme_cache`: `pages_used` against `pages_total`,
`spilled` and `restored`, `restore_failed`, `spill_skipped` for entries that
found no room, `evictions` for retention at work, `pinned` and `adopted`.
Among the knobs, `chunk_mib` paces an operation against the decode step,
`max_ops` bounds the entries held busy, `op_timeout_s` bounds a stall and
`min_tokens` keeps short entries memory-only.
