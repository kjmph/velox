# UCX Exchange

The UCX Exchange is a replacement for the inter-worker velox exchange that happens between tasks ending in a partitioned output operator and tasks having an exchange operator as source node. In Velox, this exchange is partially implemented; both the exchange server and the actual exchange source object implementations are outside the scope of Velox.

The velox UCX exchange implements all the necessary components to efficiently transfer cudf-vectors between tasks. At the core is a UCXX based transfer that directly copies the raw vector data from GPU memory to GPU memory.

## Wire compatibility

All workers in an exchange must use the same integrated UCX transport revision.
The GPU protocol combines adaptive flow control's mandatory, bounds-checked row
counts with the output transport's READY and partition-abort handshakes. Mixing
workers from the separate adaptive and CPU/GPU output transport branches, or
from older revisions, is unsupported. Restart the complete worker group when
upgrading these research branches.

## CPU row transport

CPU handshake version 2 requires a coordinated worker restart. Each side
allocates monotonically increasing stream IDs for its own receives, so late
messages cannot match a later stream. Exhaustion fails closed rather than
wrapping. The GPU wire format is unchanged.

In CPU-only builds the listener negotiates receiver-driven GET for remote
workers with distinct transport identities, peer error handling, a registered
transmit arena and native RC lanes on both sides. The listener carries setup
and terminal errors. A bounded set of UCXX progress threads owns the data
connections, not one thread per peer. Same-host, TCP and unrecognized paths
retain tagged payloads. A failed transfer after publication fails the stream;
it is never replayed on another transport.

A producer serializes directly into leased pages when possible. A READY
record identifies a bundle of page ranges; the first includes the packed
read key. The receiver reserves the actual byte count, posts reads and
returns RELEASE only after completing all reads or discarding an unissued
bundle. Delivery is in sequence order. The producer retains every lease
until the matching RELEASE, including separate references for broadcast.
Missing acknowledgements quarantine memory until teardown. Pool pressure,
oversized pages and bundles containing unregistered pages use tagged data
on the same ordered stream. No timeout authorizes page reuse.

A tagged bundle forms a barrier between GETs. The receiver posts its frame
receives and grants the transfer only after earlier reads complete. An
aborting receiver can decline a parked bundle without allocating buffers.
The sender waits for payload completion before publishing another bundle.
A producer-side abort alone is not a successful end of stream.

Use only among trusted workers. A remote read key covers the entire shared
transmit arena, not an individual task. The stream identifier, consistency
checks and range checks do not provide isolation between tenants. Reserve
headroom for the process-wide pools outside Velox query accounting, and for
per-context registration resources. The receive window is **per exchange
queue**, not a process memory limit. It covers in-flight, reordered and queued
bytes until dequeue; one oversized tagged page may proceed alone.

Set these before starting all workers (sizes in MiB):

| Variable | Default | Meaning |
| --- | ---: | --- |
| `VELOX_UCX_CPU_PROGRESS_WORKERS` | 1 | 1–8 progress workers including the listener worker |
| `VELOX_UCX_CPU_TX_MIB` | 256 | Shared transmit arena, 0 disables GET |
| `VELOX_UCX_CPU_RX_MIB` | 256 | Shared receive pool, 0 uses per-frame allocations |
| `VELOX_UCX_CPU_GET_DEPTH` | 4 | 1–16 outstanding bundles per stream; lower peer setting wins |
| `VELOX_UCX_CPU_BUNDLE_TARGET_MIB` | 8 | 1–64, combine available pages without waiting |
| `VELOX_UCX_CPU_RECEIVE_MIB` | 2048 | 64–65536, additional limit alongside queue watermarks |
| `VELOX_UCX_CPU_RESUME_PCT` | 50 | 1–99, producer resume threshold as a percentage of the output limit |

Nonzero pool sizes must be powers of two up to 65536. For a tagged-only
control use zero TX and RX on all workers. Run the CPU direct, progress and
output queue tests before testing across hosts. The software GET test uses
two local UCXX workers and does not verify RC or bandwidth.

## Prerequisites

The UCX exchange needs a system UCX built with CUDA support. On CentOS, `VELOX_ENABLE_CUDF=ON scripts/setup-centos-adapters.sh` installs UCX after CUDA, together with the other adapter dependencies. To install only CUDA and UCX, run `scripts/setup-centos-adapters.sh install_cuda install_ucx`.

UCXX must use the pinned 0.53 source plus the checked-in control-plane fairness
patch. Both bundled dependency resolvers apply it automatically. For a `SYSTEM`
installation, apply the same patch before building UCXX; see
[the dependency and fairness instructions](tests/CONTROL_PLANE_FAIRNESS.md).

## CMake Configuration

When building for the first time, this error occurs:

```
CMake Error at _build/release/_deps/geos-src/CMakeLists.txt:396 (add_custom_target):
  add_custom_target cannot create target "uninstall" because another target
  with the same name already exists.  The existing target is a custom target
  created in source directory
  "/gpfs/zc2/u/dnb/rapidsai-velox/_build/release/_deps/zstd-src/build/cmake/lib".
  See documentation for policy CMP0002 for more details.
```

Edit the file _build/release/_deps/geos-src/CMakeLists.txt, line 396 and change the target name from `uninstall` to `uninstall_geos`.

```
CUDA_ARCHITECTURES="80" EXTRA_CMAKE_FLAGS="-DVELOX_ENABLE_ARROW=ON -DVELOX_ENABLE_PARQUET=ON -DVELOX_ENABLE_BENCHMARKS=OFF -DVELOX_ENABLE_BENCHMARKS_BASIC=OFF" make cudf
```

In order to build the UCX exchange tests, add `-DVELOX_BUILD_TESTING=ON` to EXTRA_CMAKE_FLAGS above. To build only the exchange and exchange tests, run:
`cmake --build _build/release -j --target=ucx_exchange_test`.

Then for example to run tests:
`_build/release/velox/experimental/ucx-exchange/tests/ucx_exchange_test`


To build the UCXX tests:

```
cmake --build _build/release -j --target=exchange_client_tst
cmake --build _build/release -j --target=exchange_srv_tst

_build/release/velox/experimental/ucx-exchange/tests/exchange_srv_tst -logtostdout -v=3 -port <PORT>
_build/release/velox/experimental/ucx-exchange/tests/exchange_client_tst -logtostdout -v=3 -port <PORT>
```


```
To build the velox test:

cmake --build _build/release -j --target=1brc_server
cmake --build _build/release -j --target=1brc_client



CUDA_VISIBLE_DEVICES=4  UCX_TLS=^ib _build/release/velox/experimental/ucx-exchange/tests/1brc_server -inputfile /gpfs/zc2/zoltan/1brc/measurements.parquet  -logtostdout -v=3 -velox_cudf_enabled=true -velox_cudf_table_scan=true -velox_cudf_debug=true  -velox_cudf_memory_resource=pool -port <PORT> -cuda_device=0 cudfChunkSizeGB=1

CUDA_VISIBLE_DEVICES=5 UCX_LOG_LEVEL=error UCX_TCP_KEEPINTVL=1ms UCX_KEEPALIVE_INTERVAL=1ms  UCX_TLS=^ib _build/release/velox/experimental/ucx-exchange/tests/1brc_client -logtostdout -v=3 -velox_cudf_enabled=true -velox_cudf_table_scan=true -velox_cudf_debug=true  -velox_cudf_memory_resource=pool -port <PORT> -cuda_device=0

```

There's a common target called `exchange_tests` that builds all of the above:
```
cmake --build _build/release -j --target=exchange_tests
```

## Code Formatting

We use the same code formating as velox.
The pre-commit hook needs to be activate once. Then formatting happens on every commit. These are the steps:

 -   Install the Python pre-commit package locally: pip install pre-commit
 -   Change to the velox directory where the velox repository is checked out, e.g. cd ~/velox
 -   Install the pre-commit hook in that directory: ~/.local/bin/pre-commit install
    Optionally, run the pre-commit hook "offline" to format some files, e.g.: ~/.local/bin/pre-commit run --files ./velox/experimental/ucx-exchange/*

When a file is ready to commit, the pre-commit hook runs and stops the commit whenever it has re-formatted the file, then the file can be re-viewed or directly added again and committed.
