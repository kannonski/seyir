// Playback through miniaudio, behind a small C API that zig/output.zig
// declares with `extern`: miniaudio's config structs are too large to mirror.

#include "miniaudio.h"

#include <ctype.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#if defined(__APPLE__)
#include <CoreAudio/CoreAudio.h>
#endif
#if defined(__linux__)
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

typedef void (*seyir_render_fn)(void* user, float* out, ma_uint32 frames, ma_uint32 channels);
typedef void (*seyir_list_fn)(void* user, const char* name, int is_default);

typedef struct {
    const char* device; // case-insensitive substring, NULL for the default
    ma_uint32 sample_rate; // 0: the device's
    ma_uint32 channels; // 0: the device's
    ma_uint32 period_frames; // 0: miniaudio's (10 ms)
    ma_uint32 periods; // 0: miniaudio's (3)
    int exclusive;
    int verbose;
} seyir_out_config;

typedef struct {
    const char* name;
    const char* backend;
    const char* format; // what the device runs at, after miniaudio's conversion
    ma_uint32 sample_rate;
    ma_uint32 channels;
    ma_uint32 device_sample_rate;
    ma_uint32 device_channels;
    ma_uint32 period_frames;
    ma_uint32 periods;
} seyir_out_info;

typedef struct {
    ma_context ctx;
    ma_device dev;
    seyir_render_fn render;
    void* user;
    int verbose;
    atomic_uint_fast64_t underruns;
    atomic_int sched_known;
    atomic_int sched_policy;
    atomic_int sched_priority;
    int tid;
} seyir_out;

static void on_log(void* user, ma_uint32 level, const char* msg) {
    seyir_out* o = user;
    // miniaudio's ALSA backend recovers from an underrun silently and only
    // leaves this debug message behind.
    if (level == MA_LOG_LEVEL_DEBUG && strncmp(msg, "EPIPE (write)", 13) == 0) {
        atomic_fetch_add_explicit(&o->underruns, 1, memory_order_relaxed);
        return;
    }
    if (level <= MA_LOG_LEVEL_WARNING || (o->verbose && level == MA_LOG_LEVEL_INFO))
        fprintf(stderr, "miniaudio %s: %s%s", ma_log_level_to_string(level), msg,
                msg[0] && msg[strlen(msg) - 1] == '\n' ? "" : "\n");
}

// Tails decaying to silence fill the engine with denormals, which cost x86
// a hundred cycles an operation (Apple silicon nothing): flushed to zero.
void seyir_out_flush_denormals(void) {
#if defined(__x86_64__) || defined(__i386__)
    unsigned m = _mm_getcsr();
    if ((m & 0x8040) != 0x8040) _mm_setcsr(m | 0x8040); // FTZ | DAZ
#elif defined(__aarch64__)
    unsigned long long c;
    __asm__ volatile("mrs %0, fpcr" : "=r"(c));
    if (!(c & (1ull << 24))) __asm__ volatile("msr fpcr, %0" ::"r"(c | (1ull << 24))); // FZ
#endif
}

static void on_data(ma_device* dev, void* output, const void* input, ma_uint32 frames) {
    (void)input;
    seyir_out* o = dev->pUserData;
    seyir_out_flush_denormals();
#if defined(__linux__)
    if (!atomic_load_explicit(&o->sched_known, memory_order_relaxed)) {
        int policy;
        struct sched_param sp;
        if (pthread_getschedparam(pthread_self(), &policy, &sp) == 0) {
            atomic_store_explicit(&o->sched_policy, policy, memory_order_relaxed);
            atomic_store_explicit(&o->sched_priority, sp.sched_priority, memory_order_relaxed);
        }
        o->tid = (int)syscall(SYS_gettid);
        atomic_store_explicit(&o->sched_known, 1, memory_order_release);
    }
#endif
    o->render(o->user, output, frames, dev->playback.channels);
}

static ma_result context_init(seyir_out* o) {
    ma_context_config cc = ma_context_config_init();
    // Falls back to normal priority without telling when rtprio is not allowed;
    // seyir_out_sched reports what the thread got.
    cc.threadPriority = ma_thread_priority_realtime;
#if defined(__linux__)
    ma_backend backends[] = {ma_backend_alsa}; // PulseAudio comes first otherwise
    ma_result r = ma_context_init(backends, 1, &cc, &o->ctx);
#else
    ma_result r = ma_context_init(NULL, 0, &cc, &o->ctx);
#endif
    if (r == MA_SUCCESS) ma_log_register_callback(ma_context_get_log(&o->ctx), ma_log_callback_init(on_log, o));
    return r;
}

static int contains_ci(const char* hay, const char* needle) {
    size_t n = strlen(needle);
    for (; *hay; hay++) {
        size_t i = 0;
        while (i < n && hay[i] && tolower((unsigned char)hay[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == n) return 1;
    }
    return n == 0;
}

// The HAL hears of devices plugged in on the main thread's run loop unless
// told otherwise, and only an app runs one there: on its own thread instead.
void seyir_out_follow(void) {
#if defined(__APPLE__)
    CFRunLoopRef none = NULL;
    AudioObjectPropertyAddress a = { kAudioHardwarePropertyRunLoop, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    AudioObjectSetPropertyData(kAudioObjectSystemObject, &a, 0, NULL, sizeof none, &none);
#endif
}

int seyir_out_list(seyir_list_fn cb, void* user) {
    seyir_out* o = calloc(1, sizeof *o);
    if (!o) return MA_OUT_OF_MEMORY;
    ma_result r = context_init(o);
    if (r == MA_SUCCESS) {
        ma_device_info* infos;
        ma_uint32 count;
        r = ma_context_get_devices(&o->ctx, &infos, &count, NULL, NULL);
        if (r == MA_SUCCESS)
            for (ma_uint32 i = 0; i < count; i++) cb(user, infos[i].name, infos[i].isDefault);
        ma_context_uninit(&o->ctx);
    }
    free(o);
    return r;
}

int seyir_out_open(const seyir_out_config* cfg, seyir_render_fn render, void* user, seyir_out** out) {
    seyir_out* o = calloc(1, sizeof *o);
    if (!o) return MA_OUT_OF_MEMORY;
    o->render = render;
    o->user = user;
    o->verbose = cfg->verbose;
    ma_result r = context_init(o);
    if (r != MA_SUCCESS) {
        free(o);
        return r;
    }

    ma_device_config dc = ma_device_config_init(ma_device_type_playback);
    if (cfg->device) {
        ma_device_info* infos;
        ma_uint32 count;
        r = ma_context_get_devices(&o->ctx, &infos, &count, NULL, NULL);
        if (r == MA_SUCCESS) {
            r = MA_NO_DEVICE;
            // An exact name wins over a longer name that contains it.
            for (int exact = 1; exact >= 0 && r != MA_SUCCESS; exact--)
                for (ma_uint32 i = 0; i < count; i++)
                    if (exact ? strcasecmp(infos[i].name, cfg->device) == 0 : contains_ci(infos[i].name, cfg->device)) {
                        dc.playback.pDeviceID = &infos[i].id;
                        r = MA_SUCCESS;
                        break;
                    }
        }
        if (r != MA_SUCCESS) goto fail;
    }
    dc.playback.format = ma_format_f32;
    dc.playback.channels = cfg->channels;
    dc.playback.shareMode = cfg->exclusive ? ma_share_mode_exclusive : ma_share_mode_shared;
    dc.sampleRate = cfg->sample_rate;
    dc.periodSizeInFrames = cfg->period_frames;
    dc.periods = cfg->periods;
    dc.performanceProfile = ma_performance_profile_low_latency;
    dc.noPreSilencedOutputBuffer = MA_TRUE; // the engine writes every sample
    dc.noClip = MA_TRUE; // the engine soft-clips
    dc.noFixedSizedCallback = MA_TRUE; // no extra buffer: render takes any block size
    dc.dataCallback = on_data;
    dc.pUserData = o;
    r = ma_device_init(&o->ctx, &dc, &o->dev);
    if (r != MA_SUCCESS) goto fail;
    *out = o;
    return MA_SUCCESS;

fail:
    ma_context_uninit(&o->ctx);
    free(o);
    return r;
}

void seyir_out_info_get(seyir_out* o, seyir_out_info* info) {
    info->name = o->dev.playback.name;
    info->backend = ma_get_backend_name(o->ctx.backend);
    info->format = ma_get_format_name(o->dev.playback.internalFormat);
    info->sample_rate = o->dev.sampleRate;
    info->channels = o->dev.playback.channels;
    info->device_sample_rate = o->dev.playback.internalSampleRate;
    info->device_channels = o->dev.playback.internalChannels;
    info->period_frames = o->dev.playback.internalPeriodSizeInFrames;
    info->periods = o->dev.playback.internalPeriods;
}

#if defined(__linux__)
typedef struct sd_bus sd_bus;

// Realtime priority for thread `tid` from rtkit, which desktop Linux runs for
// PipeWire: without rtprio in the user's limits, miniaudio's own ask fails.
static int rtkit(int tid, int* priority) {
    void* h = dlopen("libsystemd.so.0", RTLD_NOW | RTLD_LOCAL); // left open: libsystemd does not unload cleanly
    if (!h) return 0;
    int (*open_system)(sd_bus**) = (int (*)(sd_bus**))dlsym(h, "sd_bus_open_system");
    int (*get)(sd_bus*, const char*, const char*, const char*, const char*, void*, char, void*) =
        (int (*)(sd_bus*, const char*, const char*, const char*, const char*, void*, char, void*))dlsym(h, "sd_bus_get_property_trivial");
    int (*call)(sd_bus*, const char*, const char*, const char*, const char*, void*, void**, const char*, ...) =
        (int (*)(sd_bus*, const char*, const char*, const char*, const char*, void*, void**, const char*, ...))dlsym(h, "sd_bus_call_method");
    sd_bus* (*unref)(sd_bus*) = (sd_bus * (*)(sd_bus*)) dlsym(h, "sd_bus_flush_close_unref");
    sd_bus* bus = NULL;
    if (!open_system || !get || !call || !unref || open_system(&bus) < 0) return 0;
    const char* rk = "org.freedesktop.RealtimeKit1";
    const char* path = "/org/freedesktop/RealtimeKit1";
    int32_t prio = 0;
    int64_t usec = 0;
    int ok = 0;
    if (get(bus, rk, path, rk, "MaxRealtimePriority", NULL, 'i', &prio) >= 0 && prio > 0 &&
        get(bus, rk, path, rk, "RTTimeUSecMax", NULL, 'x', &usec) >= 0 && usec > 0) {
        // rtkit serves only a process capped in realtime CPU time; the audio
        // thread blocks every period, far below the cap.
        struct rlimit rl;
        if (getrlimit(RLIMIT_RTTIME, &rl) == 0) {
            if (rl.rlim_max == RLIM_INFINITY || rl.rlim_max > (rlim_t)usec) rl.rlim_max = (rlim_t)usec;
            if (rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur > rl.rlim_max) rl.rlim_cur = rl.rlim_max;
            ok = setrlimit(RLIMIT_RTTIME, &rl) == 0 &&
                 call(bus, rk, path, rk, "MakeThreadRealtime", NULL, NULL, "tu", (uint64_t)tid, (uint32_t)prio) >= 0;
        }
    }
    unref(bus);
    if (ok) *priority = prio;
    return ok;
}
#endif

int seyir_out_start(seyir_out* o) {
    ma_result r = ma_device_start(&o->dev);
#if defined(__linux__)
    // rtkit from here, not the audio thread: its D-Bus round trips block.
    for (int i = 0; r == MA_SUCCESS && i < 1000 && !atomic_load_explicit(&o->sched_known, memory_order_acquire); i++)
        nanosleep(&(struct timespec){0, 1000000}, NULL);
    int prio;
    if (atomic_load_explicit(&o->sched_known, memory_order_acquire) &&
        atomic_load_explicit(&o->sched_policy, memory_order_relaxed) == SCHED_OTHER && rtkit(o->tid, &prio)) {
        atomic_store_explicit(&o->sched_priority, prio, memory_order_relaxed);
        atomic_store_explicit(&o->sched_policy, SCHED_RR, memory_order_relaxed);
    }
#endif
    return r;
}

void seyir_out_close(seyir_out* o) {
    ma_device_uninit(&o->dev);
    ma_context_uninit(&o->ctx);
    free(o);
}

ma_uint64 seyir_out_underruns(seyir_out* o) { return atomic_load_explicit(&o->underruns, memory_order_relaxed); }

// 1 with the audio thread's policy and priority once known (Linux only).
int seyir_out_sched(seyir_out* o, int* policy, int* priority) {
    if (!atomic_load_explicit(&o->sched_known, memory_order_acquire)) return 0;
    *policy = atomic_load_explicit(&o->sched_policy, memory_order_relaxed);
    *priority = atomic_load_explicit(&o->sched_priority, memory_order_relaxed);
    return 1;
}

const char* seyir_out_error(int r) { return ma_result_description(r); }
