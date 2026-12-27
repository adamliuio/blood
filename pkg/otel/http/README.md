# otel.http

OTLP/HTTP trace exporter, W3C `http.ClientHeaders` propagation adapters, and an async-batched
`std.Log` sink (`LogSink`) over `http.Client`. This package never opens sockets directly:
callers provide `http.Client`, `std.sys.Clock`, and (for `with_worker`) `std.tasks.Tasks`.

## Capabilities

`package.blood` declares `caps: [.Clock, .Env, .Fs, .Net, .Process, .Random, .Scheduler, .Stdio]`.
`otel.http` itself uses `.Clock`, `.Env`, and `.Scheduler` (for `std.tasks.Tasks`); the remaining
capabilities are declared for its `otel`, `http`, `log`, and `schedule` dependencies (`proto`
takes no capabilities).

## Config and fetch policy

`Config` holds the shared HTTP transport settings (construct defaults with `Config {}`):
base `endpoint` (default `http://127.0.0.1:4318`), optional exact `traces_endpoint` and
`logs_endpoint` overrides, `protocol` (`.Protobuf` or `.Json`), `compression`
(`otel.Compression.Identity` or `.Gzip`), `headers: Vec<otel.Header>` (values wrapped in
`std.Redacted<str>` so `Show` and errors never leak them), `timeout` (default 10 s),
`max_retries` (default 3), `initial_backoff` (default 100 ms), `max_backoff` (default 2 s),
and `max_response_bytes` (default 1 MiB).

- `Protocol.Json` is traces-only. `LogSink` supports `.Protobuf` only and rejects `.Json` with
  `Error.UnsupportedProtocol`.
- `Config.from_env` reads `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`,
  `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, and `OTEL_EXPORTER_OTLP_TRACES_*` /
  `OTEL_EXPORTER_OTLP_*` for `PROTOCOL`, `COMPRESSION`, `HEADERS`, and `TIMEOUT`. Values are
  trimmed of ASCII space and tab (OWS) only so CR/LF are caught by `Config.validate`; OWS-only
  values count as unset and fall back from `TRACES_*` to the generic variable.
  `LogSink.Config.from_env` inherits `Config.from_env` plus `OTEL_SERVICE_NAME`, so `TRACES_*`
  overrides apply to its shared `http` config; `LOGS_*` equivalents other than
  `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` are not read separately.
- `Config.validate` rejects non-HTTP(S) schemes, userinfo (including `http://@host`), empty
  hosts, port 0, query strings, fragments, invalid durations (including `timeout <= 0` and
  `max_backoff < initial_backoff`), and invalid header names/values.
- `traces_url` and `logs_url` trim OWS, strip trailing slashes, and append `/v1/traces` or
  `/v1/logs` unless already present.
- `Content-Type` and `Content-Encoding` are managed by the transport; caller-supplied headers
  with those names are ignored (case-insensitively), while duplicate custom headers are kept.
- Responses are read up to `max_response_bytes`. A 2xx response exceeding `max_response_bytes`
  fails immediately without retrying (`"OTLP response too large"`).
- Retries apply to `429`, `502`, `503`, `504` (honoring integer `Retry-After` seconds capped at
  `max_backoff`) and transient transport/DNS/connect/timeout/body-read errors. Retries are
  best-effort at-least-once (OTLP does not guarantee deduplication by trace or span ID); any 2xx
  response, including `partialSuccess` with rejected items, is terminal and never retried.

`client_fetch_config(endpoint)` returns an `http.ClientFetchConfig` that enables cleartext HTTP
and private IPs only for the IPv4 loopback literal `127.0.0.1` (with a valid non-zero port when
given, without userinfo, query, or fragment). Every other endpoint keeps the fail-closed default
policy (including `[::1]`, since `http`'s live transports currently reject IPv6 addresses).
The returned `ClientFetchConfig` widens `allow_http` and `allow_private_ips` **scope-wide** for
that `ClientFetch` layer, not as a per-host allowlist, so keep it dedicated to OTLP or shadow it
with `http.Client.Live` inside `body` for outbound application calls. For remote HTTPS
collectors, use `http.Client.Live` (note that `pkg/tls` is unaudited).

## Exporter

`Exporter` exports `otel` traces with reusable encoding, gzip, DEFLATE scratch, and batch-drain
buffers:

- `Exporter.new(config)`
- `Exporter.export_traces(req)` and `Exporter.export_spans(resource, spans)`
- `Exporter.flush_batch(mut batch)` and `Exporter.flush_all(mut batch)` for `otel.BatchProcessor`
- `Exporter.flush_shared_batch(shared)` and `Exporter.flush_shared_all(shared)` for
  `otel.SharedBatchProcessor` (`flush_shared_all` is capped at `shared.len()` at entry)

## Propagation

- `inject_trace_context(ctx, mut headers)` / `extract_trace_context(headers)`
- `inject_baggage(bag, mut headers)` / `extract_baggage(headers)`

`extract_trace_context` returns `.None` when `traceparent` is missing, duplicated, or malformed,
and merges multiple `tracestate` headers in order. `extract_baggage` merges multiple `baggage`
headers under the cumulative raw-byte cap.

## LogSink, Queue, and with_worker

`Queue.new(capacity)` creates a bounded, linear queue (failing with `Error.InvalidQueueCapacity`
when `capacity == 0`); consume it with `Queue.close`, or call `Queue.shutdown` to close while
keeping `dropped()`, `failed()`, and `last_error()` readable.

`LogSink(queue, min_level)` is a self-wrapping `std.Log` layer that queues log events and
completed spans while forwarding every operation downstream. Spans are encoded with core
`otel`'s Protobuf trace codec; log events use a package-private OTLP v1 Protobuf encoder.
Collector `partial_success` `error_message` text is discarded so redacted headers cannot be
echoed into `Queue.last_error()`.

`drain_once` pops and exports one batch without blocking. `run_worker` loops on the queue with
`flush_interval` and `shutdown_timeout` (returning immediately when `owner_tid` matches the
current thread while the queue is open, guarding against inline `fork`). `with_worker` forks a
worker, then shuts down, joins, and drains remaining items on `defer`.

An already-in-flight steady-state HTTP request may finish up to `config.http.timeout` (default
10 s) past `config.shutdown_timeout` (and an active backoff sleep slice up to 50 ms), while
response-body reads and subsequent retries/batches obey the shared `config.shutdown_timeout`
deadline.

Because Blood's `provide` is lexically scoped and topologically sorts distinct-service layers
inside a single `provide { ... }`, always provide `std.Log.Null` and `http.Client` in an
**enclosing outer** `provide` block and `LogSink` in a **nested inner** `provide` block so a
logging `http.Client` cannot wire to `LogSink` and recurse:

```blood
provide { std.sys.Host, std.Log.Null, http.DnsLookup, http.ClientFetch(otel.http.client_fetch_config(config.http.endpoint)), std.tasks.PoolTasks } {
    otel.http.with_worker<u64>(queue, config, { =>
        provide { otel.http.LogSink(queue, config.min_level) } {
            std.Log.info("hello")
            0u64
        }
    })
}
```

Active spans are tracked per job (`std.tasks.job_id()`, falling back to `std.perf.thread_id()`
only when `job_id()` returns `0`); spans crossing `fork` need an explicit `std.Log.span_at`
parent.
