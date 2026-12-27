#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef uint64_t (*tick_fn)(uint64_t, uint64_t);
typedef uint64_t (*version_fn)(void);

static int read_abi(const char *image, char hash[32]) {
    char path[4096], bytes[128];
    const char prefix[] = "{\"schema\":\"blood.hot_state_abi.v3\",\"hash\":\"";
    int len = snprintf(path, sizeof(path), "%s.state-abi.json", image);
    if (len < 0 || (size_t)len >= sizeof(path)) return 0;
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    size_t n = fread(bytes, 1, sizeof(bytes), file);
    int failed = ferror(file);
    if (fclose(file) || failed || n != sizeof(prefix) - 1 + 32 + 3) return 0;
    if (memcmp(bytes, prefix, sizeof(prefix) - 1) || memcmp(bytes + n - 3, "\"}\n", 3)) return 0;
    for (size_t i = 0; i < 32; ++i) {
        char ch = bytes[sizeof(prefix) - 1 + i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return 0;
        hash[i] = ch;
    }
    return 1;
}

static int load_plugin(const char *host_abi, const char *path, void **image_out,
                       tick_fn *tick_out, version_fn *version_out) {
    char host[32], next[32];
    if (!read_abi(host_abi, host)) {
        fprintf(stderr, "hot-reload: cannot read host state ABI '%s.state-abi.json'\n", host_abi);
        return 2;
    }
    if (!read_abi(path, next)) {
        fprintf(stderr, "hot-reload: cannot read plugin state ABI '%s.state-abi.json'\n", path);
        return 2;
    }
    if (memcmp(host, next, 32) != 0) {
        fprintf(stderr, "hot-reload: state ABI mismatch for '%s' (rejected before loading)\n", path);
        return 1;
    }
    void *loaded = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!loaded) {
        fprintf(stderr, "hot-reload: dlopen '%s' failed: %s\n", path, dlerror());
        return 2;
    }
    tick_fn tick = (tick_fn)dlsym(loaded, "hot_tick");
    version_fn version = (version_fn)dlsym(loaded, "hot_version");
    if (!tick || !version) {
        fprintf(stderr, "hot-reload: '%s' is missing hot_tick/hot_version\n", path);
        dlclose(loaded);
        return 2;
    }
    *image_out = loaded;
    *tick_out = tick;
    *version_out = version;
    printf("hot-reload loaded version=%llu source=%s\n", (unsigned long long)version(), path);
    fflush(stdout);
    return 0;
}

static int env_int(const char *name, int fallback) {
    const char *raw = getenv(name);
    if (!raw || !*raw) return fallback;
    return atoi(raw);
}

int32_t hot_run(uint64_t handle) {
    const char *host_abi = getenv("HOT_HOST_ABI");
    const char *plugin = getenv("HOT_PLUGIN");
    if (!host_abi || !plugin) {
        fprintf(stderr, "hot-reload: set HOT_HOST_ABI and HOT_PLUGIN\n");
        return 2;
    }
    int iterations = env_int("HOT_ITERATIONS", 12);
    int tick_ms = env_int("HOT_TICK_MS", 150);
    void *image = NULL;
    tick_fn tick = NULL;
    version_fn version = NULL;
    int rc = load_plugin(host_abi, plugin, &image, &tick, &version);
    if (rc != 0) return rc;
    if (getenv("HOT_CHECK_ONLY")) {
        dlclose(image);
        return 0;
    }
    struct stat watched;
    int have_stat = stat(plugin, &watched) == 0;
    for (int i = 0; i < iterations; ++i) {
        uint64_t count = tick(handle, 1u);
        uint64_t ver = version();
        printf("hot-reload tick=%d count=%llu version=%llu\n",
               i, (unsigned long long)count, (unsigned long long)ver);
        fflush(stdout);
        usleep((useconds_t)(tick_ms * 1000));
        struct stat now;
        if (!have_stat || stat(plugin, &now) != 0) continue;
        if (now.st_mtime == watched.st_mtime && now.st_size == watched.st_size &&
            now.st_ino == watched.st_ino) continue;
        watched = now;
        void *next_image = NULL;
        tick_fn next_tick = NULL;
        version_fn next_version = NULL;
        rc = load_plugin(host_abi, plugin, &next_image, &next_tick, &next_version);
        if (rc == 0) {
            dlclose(image);
            image = next_image;
            tick = next_tick;
            version = next_version;
        } else {
            fprintf(stderr, "hot-reload: keeping previous generation after refusing '%s'\n", plugin);
        }
    }
    dlclose(image);
    return 0;
}
