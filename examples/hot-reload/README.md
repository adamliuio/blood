# State-preserving hot reload example

A minimal `--export-rt` host and `--emit dylib --state-type` plugin pair showing Blood's
state-preserving hot reload with the compiler's `std.hot` box table and state-ABI sidecar:

- `src/state.blood` defines `@repr(C) State { count, stride }`. The compiler emits
  `*.state-abi.json` (`blood.hot_state_abi.v3`) beside both the host and every plugin image.
- `src/host.blood` is the `--export-rt` executable. It creates one `std.hot` box for `State` and
  hands the handle to `host.c` (the C shim in this package).
- `src/tick.blood` is the reloadable plugin: `hot_tick(handle, delta)` mutates the persistent
  box through `std.hot.try_with_box_mut`, and `hot_version()` names the generation. `hot_tick`
  calls `hot_version()` so both `@export`s stay in the dylib closure.
- `host.c` validates the plugin's state-ABI hash against the host's sidecar before every
  `dlopen`, swaps generations when the plugin file changes, and refuses incompatible layouts
  before loading them. The previous generation stays active on refusal.

Build and run from this directory:

```sh
BLOOD=${BLOOD:-blood}
mkdir -p out
$BLOOD build hot_reload.host_main --dev --export-rt --state-type hot_reload.State -o out/host
$BLOOD build hot_reload.hot_tick --dev --emit dylib --state-type hot_reload.State -o out/tick.dylib
HOT_HOST_ABI=out/host HOT_PLUGIN=out/tick.dylib HOT_ITERATIONS=24 HOT_TICK_MS=120 ./out/host
```

While the host prints `hot-reload tick=... version=1`, edit the increment in `src/tick.blood`
(for example `10u64 * delta * s.stride`) and `hot_version` to `2u64`, then rebuild
`out/tick.dylib` with the same command. The next tick line switches to `version=2` while
`count` continues from its previous value. Rebuilding with a changed `State` layout (or swapping
field order) makes the host report a state-ABI mismatch and keep the running generation.

## Migration across incompatible layouts

The sidecar intentionally rejects layout changes by default. For an app that needs to add or
rename fields during a live session (upstream #780), use the versioned handoff pattern:

1. Pause updates and have the old generation export a stable snapshot function that writes its
   fields into a host-owned byte buffer (or flat `u64` cells) — never the typed handle itself.
2. Load the new generation with its own `StateV2` type and state-ABI sidecar; do not compare its
   hash with the old host's `StateV1` sidecar. Keep the old image open until migration commits.
3. Call `new_generation.restore(snapshot_bytes)` to construct a new `std.hot` box with
   application-specified defaults/renames and validate it.
4. Only after `restore` succeeds, discard the old handle/image and swap the tick entry point. If
   it fails, keep the old generation and surface the diagnostic.

This example keeps the strict ABI check in `host.c` as the safe default; a production dev host
would add the snapshot/restore exports above and perform the handoff in `hot_run`.
