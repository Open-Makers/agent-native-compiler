#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ANC_CAP_AUDIT_RECORD = 0,
    ANC_CAP_GFX_CLEAR = 1,
    ANC_CAP_GFX_RECT = 2,
    ANC_CAP_LOG_I64 = 3,
    ANC_CAP_RAM_LOAD = 4,
    ANC_CAP_RAM_STORE = 5,
    ANC_CAP_VAULT_ACCUMULATE = 6,
    ANC_CAP_VAULT_INSPECT = 7
};

enum {
    ANC_TY_I64 = 0,
    ANC_TY_BOOL = 1,
    ANC_TY_REF_BUF = 2,
    ANC_TY_REF_MUT_BUF = 3
};

#define ANC_MAX_CAP_ARGS 8

typedef struct {
    int kind;
    int argc;
    int param_tys[ANC_MAX_CAP_ARGS];
    int ret_ty;
} AncCapDesc;

#include "anc_config.h"

enum {
    ANC_TRAP_NONE = 0,
    ANC_TRAP_OUT_OF_FUEL = 1,
    ANC_TRAP_BUFFER_LIMIT = 2,
    ANC_TRAP_INVALID_HANDLE = 3,
    ANC_TRAP_DOUBLE_FREE = 4,
    ANC_TRAP_UNDECLARED_CAP = 5,
    ANC_TRAP_ARG_MISMATCH = 6,
    ANC_TRAP_CAP_FAILED = 7,
    ANC_TRAP_ALLOC_FAILED = 8
};

typedef struct {
    int64_t val;
    uint8_t alive;
} AncBufSlot;

typedef struct {
    uint64_t fuel;       /* offset 0 - accessed directly by Cranelift codegen */
    uint64_t trap_flag;  /* offset 8 - accessed directly by Cranelift codegen */
    AncBufSlot *buffers;
    size_t buffers_len;
    size_t buffers_cap;
    size_t live_buffers;
    uint64_t buffers_allocated;
    uint64_t buffers_dropped;
    uint64_t pixel_writes_this_call;
    int trap_kind;
} AncRuntimeCtx;

typedef char anc_assert_fuel_off[(offsetof(AncRuntimeCtx, fuel) == 0) ? 1 : -1];
typedef char anc_assert_trap_off[(offsetof(AncRuntimeCtx, trap_flag) == 8) ? 1 : -1];

extern int64_t __anc_entry(void *ctx, const int64_t *args);

static uint32_t g_framebuffer[ANC_SCREEN_W * ANC_SCREEN_H];
static uint32_t g_framebuffer_snap[ANC_SCREEN_W * ANC_SCREEN_H];
static int64_t g_ram[ANC_RAM_SLOTS];
static int64_t g_ram_snap[ANC_RAM_SLOTS];

static int64_t anc_sat_add_i64(int64_t a, int64_t b) {
    uint64_t ua = (uint64_t)a;
    uint64_t ub = (uint64_t)b;
    uint64_t res = ua + ub;
    if (((ua ^ res) & (ub ^ res)) >> 63) {
        return (a < 0) ? INT64_MIN : INT64_MAX;
    }
    return (int64_t)res;
}

static uint64_t anc_sat_add_u64(uint64_t a, uint64_t b) {
    if (UINT64_MAX - a < b) {
        return UINT64_MAX;
    }
    return a + b;
}

static int64_t anc_clamp_i64(int64_t val, int64_t lo, int64_t hi) {
    if (val < lo) {
        return lo;
    }
    if (val > hi) {
        return hi;
    }
    return val;
}

static const char *anc_trap_name(int trap_kind) {
    switch (trap_kind) {
        case ANC_TRAP_NONE:
            return "none";
        case ANC_TRAP_OUT_OF_FUEL:
            return "OutOfFuel";
        case ANC_TRAP_BUFFER_LIMIT:
            return "BufferLimitExceeded";
        case ANC_TRAP_INVALID_HANDLE:
            return "InvalidBufferHandle";
        case ANC_TRAP_DOUBLE_FREE:
            return "DoubleFree";
        case ANC_TRAP_UNDECLARED_CAP:
            return "UndeclaredCapabilityCall";
        case ANC_TRAP_ARG_MISMATCH:
            return "ArgumentCountMismatch";
        case ANC_TRAP_CAP_FAILED:
            return "CapabilityFailed";
        case ANC_TRAP_ALLOC_FAILED:
            return "HostAllocationFailed";
        default:
            return "UnknownTrap";
    }
}

static void anc_set_trap(AncRuntimeCtx *ctx, int kind) {
    if (ctx != NULL) {
        ctx->trap_kind = kind;
        ctx->trap_flag = 1;
    }
}

void __anc_out_of_fuel(void *ctx_raw) {
    AncRuntimeCtx *ctx = (AncRuntimeCtx *)ctx_raw;
    anc_set_trap(ctx, ANC_TRAP_OUT_OF_FUEL);
}

int64_t __anc_alloc_buf(void *ctx_raw, int64_t init_val) {
    AncRuntimeCtx *ctx = (AncRuntimeCtx *)ctx_raw;
    if (ctx == NULL) {
        return -1;
    }
    if (ANC_MAX_LIVE_BUFFERS == 0 || (uint64_t)ctx->live_buffers >= ANC_MAX_LIVE_BUFFERS) {
        anc_set_trap(ctx, ANC_TRAP_BUFFER_LIMIT);
        return -1;
    }
    if (ctx->buffers_len == ctx->buffers_cap) {
        size_t new_cap = (ctx->buffers_cap == 0) ? 64u : (ctx->buffers_cap * 2u);
        if (new_cap < ctx->buffers_cap || new_cap > SIZE_MAX / sizeof(AncBufSlot)) {
            anc_set_trap(ctx, ANC_TRAP_ALLOC_FAILED);
            return -1;
        }
        AncBufSlot *next = (AncBufSlot *)realloc(ctx->buffers, new_cap * sizeof(AncBufSlot));
        if (next == NULL) {
            anc_set_trap(ctx, ANC_TRAP_ALLOC_FAILED);
            return -1;
        }
        ctx->buffers = next;
        ctx->buffers_cap = new_cap;
    }
    size_t idx = ctx->buffers_len;
    ctx->buffers[idx].val = init_val;
    ctx->buffers[idx].alive = 1u;
    ctx->buffers_len += 1u;
    ctx->live_buffers += 1u;
    ctx->buffers_allocated += 1u;
    return (int64_t)idx;
}

int64_t __anc_buf_read(void *ctx_raw, int64_t handle) {
    AncRuntimeCtx *ctx = (AncRuntimeCtx *)ctx_raw;
    if (ctx == NULL) {
        return 0;
    }
    if (handle < 0 || (uint64_t)handle >= (uint64_t)ctx->buffers_len) {
        anc_set_trap(ctx, ANC_TRAP_INVALID_HANDLE);
        return 0;
    }
    size_t idx = (size_t)handle;
    if (!ctx->buffers[idx].alive) {
        anc_set_trap(ctx, ANC_TRAP_INVALID_HANDLE);
        return 0;
    }
    return ctx->buffers[idx].val;
}

void __anc_buf_write(void *ctx_raw, int64_t handle, int64_t val) {
    AncRuntimeCtx *ctx = (AncRuntimeCtx *)ctx_raw;
    if (ctx == NULL) {
        return;
    }
    if (handle < 0 || (uint64_t)handle >= (uint64_t)ctx->buffers_len) {
        anc_set_trap(ctx, ANC_TRAP_INVALID_HANDLE);
        return;
    }
    size_t idx = (size_t)handle;
    if (!ctx->buffers[idx].alive) {
        anc_set_trap(ctx, ANC_TRAP_INVALID_HANDLE);
        return;
    }
    ctx->buffers[idx].val = val;
}

void __anc_drop_buf(void *ctx_raw, int64_t handle) {
    AncRuntimeCtx *ctx = (AncRuntimeCtx *)ctx_raw;
    if (ctx == NULL) {
        return;
    }
    if (handle < 0 || (uint64_t)handle >= (uint64_t)ctx->buffers_len) {
        anc_set_trap(ctx, ANC_TRAP_INVALID_HANDLE);
        return;
    }
    size_t idx = (size_t)handle;
    if (!ctx->buffers[idx].alive) {
        anc_set_trap(ctx, ANC_TRAP_DOUBLE_FREE);
        return;
    }
    ctx->buffers[idx].alive = 0u;
    ctx->live_buffers -= 1u;
    ctx->buffers_dropped += 1u;
}

int64_t __anc_call_cap(void *ctx_raw, int64_t cap_idx, const int64_t *args_ptr, int64_t argc) {
    AncRuntimeCtx *ctx = (AncRuntimeCtx *)ctx_raw;
    if (ctx == NULL) {
        return 0;
    }
    if (cap_idx < 0 || (uint64_t)cap_idx >= (uint64_t)ANC_CAP_COUNT) {
        anc_set_trap(ctx, ANC_TRAP_UNDECLARED_CAP);
        return 0;
    }
    const AncCapDesc *desc = &anc_cap_table[(size_t)cap_idx];
    if (argc < 0 || argc != (int64_t)desc->argc) {
        anc_set_trap(ctx, ANC_TRAP_ARG_MISMATCH);
        return 0;
    }
    if (argc > 0 && args_ptr == NULL) {
        anc_set_trap(ctx, ANC_TRAP_ARG_MISMATCH);
        return 0;
    }

    for (int i = 0; i < desc->argc; i++) {
        int ty = desc->param_tys[i];
        if (ty == ANC_TY_REF_BUF || ty == ANC_TY_REF_MUT_BUF) {
            int64_t handle = args_ptr[i];
            if (handle < 0 || (uint64_t)handle >= (uint64_t)ctx->buffers_len ||
                !ctx->buffers[(size_t)handle].alive) {
                anc_set_trap(ctx, ANC_TRAP_INVALID_HANDLE);
                return 0;
            }
        }
    }

    int64_t ret = 0;
    switch (desc->kind) {
        case ANC_CAP_GFX_CLEAR: {
            uint64_t pixels = (uint64_t)ANC_SCREEN_W * (uint64_t)ANC_SCREEN_H;
            uint64_t next_writes = anc_sat_add_u64(ctx->pixel_writes_this_call, pixels);
            if (next_writes > ANC_MAX_PIXEL_WRITES) {
                anc_set_trap(ctx, ANC_TRAP_CAP_FAILED);
                return 0;
            }
            ctx->pixel_writes_this_call = next_writes;
            uint32_t color = ((uint32_t)args_ptr[0]) & 0x00FFFFFFu;
            for (size_t i = 0; i < (size_t)(ANC_SCREEN_W * ANC_SCREEN_H); i++) {
                g_framebuffer[i] = color;
            }
            ret = 0;
            break;
        }
        case ANC_CAP_GFX_RECT: {
            int64_t x = args_ptr[0];
            int64_t y = args_ptr[1];
            int64_t w = args_ptr[2];
            int64_t h = args_ptr[3];
            int64_t rgb = args_ptr[4];
            if (w <= 0 || h <= 0) {
                ret = 0;
                break;
            }
            size_t x0 = (size_t)anc_clamp_i64(x, 0, ANC_SCREEN_W);
            size_t x1 = (size_t)anc_clamp_i64(anc_sat_add_i64(x, w), 0, ANC_SCREEN_W);
            size_t y0 = (size_t)anc_clamp_i64(y, 0, ANC_SCREEN_H);
            size_t y1 = (size_t)anc_clamp_i64(anc_sat_add_i64(y, h), 0, ANC_SCREEN_H);
            if (x0 >= x1 || y0 >= y1) {
                ret = 0;
                break;
            }
            uint64_t area = (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
            uint64_t next_writes = anc_sat_add_u64(ctx->pixel_writes_this_call, area);
            if (next_writes > ANC_MAX_PIXEL_WRITES) {
                anc_set_trap(ctx, ANC_TRAP_CAP_FAILED);
                return 0;
            }
            ctx->pixel_writes_this_call = next_writes;
            uint32_t color = ((uint32_t)rgb) & 0x00FFFFFFu;
            for (size_t row = y0; row < y1; row++) {
                size_t row_start = row * (size_t)ANC_SCREEN_W;
                for (size_t col = x0; col < x1; col++) {
                    g_framebuffer[row_start + col] = color;
                }
            }
            ret = (int64_t)area;
            break;
        }
        case ANC_CAP_RAM_LOAD: {
            int64_t addr = args_ptr[0];
            if (addr < 0 || addr >= ANC_RAM_SLOTS) {
                anc_set_trap(ctx, ANC_TRAP_CAP_FAILED);
                return 0;
            }
            ret = g_ram[(size_t)addr];
            break;
        }
        case ANC_CAP_RAM_STORE: {
            int64_t addr = args_ptr[0];
            int64_t val = args_ptr[1];
            if (addr < 0 || addr >= ANC_RAM_SLOTS) {
                anc_set_trap(ctx, ANC_TRAP_CAP_FAILED);
                return 0;
            }
            g_ram[(size_t)addr] = val;
            ret = val;
            break;
        }
        case ANC_CAP_VAULT_ACCUMULATE: {
            if (desc->param_tys[0] != ANC_TY_REF_MUT_BUF) {
                anc_set_trap(ctx, ANC_TRAP_CAP_FAILED);
                return 0;
            }
            size_t idx = (size_t)args_ptr[0];
            int64_t delta = args_ptr[1];
            int64_t cur = ctx->buffers[idx].val;
            int64_t next = anc_sat_add_i64(cur, delta);
            ctx->buffers[idx].val = next;
            ret = next;
            break;
        }
        case ANC_CAP_VAULT_INSPECT: {
            if (desc->param_tys[0] != ANC_TY_REF_BUF && desc->param_tys[0] != ANC_TY_REF_MUT_BUF) {
                anc_set_trap(ctx, ANC_TRAP_CAP_FAILED);
                return 0;
            }
            size_t idx = (size_t)args_ptr[0];
            ret = ctx->buffers[idx].val;
            break;
        }
        case ANC_CAP_LOG_I64:
        case ANC_CAP_AUDIT_RECORD: {
            ret = args_ptr[0];
            break;
        }
        default: {
            anc_set_trap(ctx, ANC_TRAP_UNDECLARED_CAP);
            return 0;
        }
    }

    if (desc->ret_ty == ANC_TY_BOOL) {
        return (ret != 0) ? 1 : 0;
    }
    return ret;
}

static void anc_ctx_reset_frame(AncRuntimeCtx *ctx) {
    ctx->fuel = ANC_MAX_FUEL;
    ctx->trap_flag = 0;
    ctx->buffers_len = 0;
    ctx->live_buffers = 0;
    ctx->buffers_allocated = 0;
    ctx->buffers_dropped = 0;
    ctx->pixel_writes_this_call = 0;
    ctx->trap_kind = ANC_TRAP_NONE;
}

static int anc_step_frame(AncRuntimeCtx *ctx, int64_t tick, int64_t input, int64_t *out_ret) {
    memcpy(g_framebuffer_snap, g_framebuffer, sizeof(g_framebuffer));
    memcpy(g_ram_snap, g_ram, sizeof(g_ram));

    anc_ctx_reset_frame(ctx);
    int64_t args[2] = { tick, input };
    int64_t ret = __anc_entry(ctx, args);
    if (ctx->trap_flag != 0) {
        memcpy(g_framebuffer, g_framebuffer_snap, sizeof(g_framebuffer));
        memcpy(g_ram, g_ram_snap, sizeof(g_ram));
        return 0;
    }
    *out_ret = ret;
    return 1;
}

static uint64_t anc_framebuffer_fnv1a(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < (size_t)(ANC_SCREEN_W * ANC_SCREEN_H); i++) {
        uint32_t px = g_framebuffer[i] & 0x00FFFFFFu;
        uint8_t bytes[4] = {
            (uint8_t)(px & 0xFFu),
            (uint8_t)((px >> 8) & 0xFFu),
            (uint8_t)((px >> 16) & 0xFFu),
            0u
        };
        for (size_t b = 0; b < 4; b++) {
            h ^= (uint64_t)bytes[b];
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

static int anc_parse_u64_strict(const char *s, uint64_t *out) {
    if (s == NULL || *s == '\0') {
        return 0;
    }
    if (*s == '-' || *s == '+' || isspace((unsigned char)*s)) {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return 0;
    }
    *out = (uint64_t)val;
    return 1;
}

static int anc_parse_i64_slice(const char *start, const char *end_ptr, int64_t *out) {
    if (start >= end_ptr) {
        return 0;
    }
    size_t len = (size_t)(end_ptr - start);
    if (len >= 64) {
        return 0;
    }
    char buf[64];
    memcpy(buf, start, len);
    buf[len] = '\0';
    if (isspace((unsigned char)buf[0])) {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    long long val = strtoll(buf, &end, 10);
    if (errno != 0 || end == buf || *end != '\0') {
        return 0;
    }
    *out = (int64_t)val;
    return 1;
}

static int anc_parse_headless_inputs(const char *env_val, int64_t **out_vals, size_t *out_len) {
    *out_vals = NULL;
    *out_len = 0;
    if (env_val == NULL || *env_val == '\0') {
        return 1;
    }
    size_t cap = 16;
    size_t len = 0;
    int64_t *vals = (int64_t *)malloc(cap * sizeof(int64_t));
    if (vals == NULL) {
        return 0;
    }
    const char *p = env_val;
    for (;;) {
        const char *comma = strchr(p, ',');
        const char *seg_end = (comma != NULL) ? comma : (p + strlen(p));
        int64_t parsed = 0;
        if (!anc_parse_i64_slice(p, seg_end, &parsed)) {
            free(vals);
            return 0;
        }
        if (len == cap) {
            size_t next_cap = cap * 2u;
            int64_t *next = (int64_t *)realloc(vals, next_cap * sizeof(int64_t));
            if (next == NULL) {
                free(vals);
                return 0;
            }
            vals = next;
            cap = next_cap;
        }
        vals[len++] = parsed;
        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }
    *out_vals = vals;
    *out_len = len;
    return 1;
}

static int anc_run_headless(const char *frames_str) {
    uint64_t frames = 0;
    if (!anc_parse_u64_strict(frames_str, &frames)) {
        fprintf(stderr, "Invalid ANC_HEADLESS_FRAMES value: '%s'\n", frames_str);
        return 2;
    }

    int64_t *inputs = NULL;
    size_t input_count = 0;
    const char *input_env = getenv("ANC_HEADLESS_INPUT");
    if (!anc_parse_headless_inputs(input_env, &inputs, &input_count)) {
        fprintf(stderr, "Invalid ANC_HEADLESS_INPUT value: '%s'\n", input_env ? input_env : "");
        return 2;
    }

    const char *continue_env = getenv("ANC_HEADLESS_CONTINUE_ON_TRAP");
    int continue_on_trap = (continue_env != NULL && strcmp(continue_env, "1") == 0);

    AncRuntimeCtx ctx;
    memset(&ctx, 0, sizeof(ctx));

    int64_t tick = 0;
    int64_t last_return = 0;
    uint64_t last_fuel_consumed = 0;
    uint64_t total_fuel_consumed = 0;
    uint64_t total_buffers_allocated = 0;
    uint64_t total_buffers_dropped = 0;
    uint64_t traps = 0;

    for (uint64_t frame = 0; frame < frames; frame++) {
        int64_t input = 0;
        if (input_count == 1) {
            input = inputs[0];
        } else if (input_count > 1 && frame < (uint64_t)input_count) {
            input = inputs[frame];
        }
        int64_t ret = 0;
        if (!anc_step_frame(&ctx, tick, input, &ret)) {
            traps += 1;
            fprintf(
                stderr,
                "Runtime trap on frame %" PRIu64 " (tick %" PRId64 "): %s\n",
                frame,
                tick,
                anc_trap_name(ctx.trap_kind)
            );
            if (!continue_on_trap) {
                free(ctx.buffers);
                free(inputs);
                return 1;
            }
            continue;
        }
        if (ctx.live_buffers != 0) {
            fprintf(
                stderr,
                "Buffer leak detected on frame %" PRIu64 ": %zu live buffers remaining\n",
                frame,
                ctx.live_buffers
            );
            free(ctx.buffers);
            free(inputs);
            return 1;
        }
        tick = (int64_t)((uint64_t)tick + 1ULL);
        last_return = ret;
        last_fuel_consumed = (ctx.fuel <= ANC_MAX_FUEL) ? (ANC_MAX_FUEL - ctx.fuel) : 0ULL;
        total_fuel_consumed += last_fuel_consumed;
        total_buffers_allocated += ctx.buffers_allocated;
        total_buffers_dropped += ctx.buffers_dropped;
    }

    uint64_t fb_hash = anc_framebuffer_fnv1a();
    printf(
        "{\"frames\":%llu,\"traps\":%llu,\"last_return\":%lld,\"last_fuel_consumed\":%llu,"
        "\"total_fuel_consumed\":%llu,\"buffers_allocated\":%llu,"
        "\"buffers_dropped\":%llu,\"live_buffers_remaining\":%zu,"
        "\"fb_fnv1a\":\"%016llx\"}\n",
        (unsigned long long)frames,
        (unsigned long long)traps,
        (long long)last_return,
        (unsigned long long)last_fuel_consumed,
        (unsigned long long)total_fuel_consumed,
        (unsigned long long)total_buffers_allocated,
        (unsigned long long)total_buffers_dropped,
        ctx.live_buffers,
        (unsigned long long)fb_hash
    );

    free(ctx.buffers);
    free(inputs);
    return 0;
}

#ifdef __APPLE__

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>

@interface AncArcadeView : NSView {
    BOOL _keyDown[256];
}
- (void)clearKeys;
- (int64_t)currentInputMask;
@end

@implementation AncArcadeView

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (void)clearKeys {
    memset(_keyDown, 0, sizeof(_keyDown));
}

- (int64_t)currentInputMask {
    int64_t mask = 0;
    if (_keyDown[123] || _keyDown[0]) {
        mask |= 1; /* INPUT_LEFT: Left arrow or A */
    }
    if (_keyDown[124] || _keyDown[2]) {
        mask |= 2; /* INPUT_RIGHT: Right arrow or D */
    }
    if (_keyDown[49] || _keyDown[126] || _keyDown[13]) {
        mask |= 4; /* INPUT_JUMP: Space, Up arrow, or W */
    }
    if (_keyDown[15]) {
        mask |= 8; /* INPUT_RESET: R */
    }
    return mask;
}

- (void)keyDown:(NSEvent *)event {
    if ([event isARepeat]) {
        return;
    }
    unsigned short code = [event keyCode];
    if (code == 53) {
        [NSApp terminate:nil];
        return;
    }
    if (code < 256) {
        _keyDown[code] = YES;
    }
}

- (void)keyUp:(NSEvent *)event {
    unsigned short code = [event keyCode];
    if (code < 256) {
        _keyDown[code] = NO;
    }
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    NSGraphicsContext *nsCtx = [NSGraphicsContext currentContext];
    if (nsCtx == nil) {
        return;
    }
    CGContextRef cg = [nsCtx CGContext];
    CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
    if (colorSpace == NULL) {
        return;
    }
    CGContextRef bmp = CGBitmapContextCreate(
        g_framebuffer,
        (size_t)ANC_SCREEN_W,
        (size_t)ANC_SCREEN_H,
        8,
        (size_t)ANC_SCREEN_W * sizeof(uint32_t),
        colorSpace,
        kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst
    );
    if (bmp != NULL) {
        CGImageRef image = CGBitmapContextCreateImage(bmp);
        if (image != NULL) {
            CGContextSetInterpolationQuality(cg, kCGInterpolationNone);
            CGContextDrawImage(cg, NSRectToCGRect(self.bounds), image);
            CGImageRelease(image);
        }
        CGContextRelease(bmp);
    }
    CGColorSpaceRelease(colorSpace);
}

@end

@interface AncAppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate> {
    AncRuntimeCtx _ctx;
    int64_t _tick;
    BOOL _trapLogged;
    NSWindow *_window;
    AncArcadeView *_arcadeView;
    NSTimer *_timer;
}
- (instancetype)initWithWindow:(NSWindow *)window view:(AncArcadeView *)view;
- (void)onTick:(NSTimer *)timer;
@end

@implementation AncAppDelegate

- (instancetype)initWithWindow:(NSWindow *)window view:(AncArcadeView *)view {
    self = [super init];
    if (self != nil) {
        memset(&_ctx, 0, sizeof(_ctx));
        _tick = 0;
        _trapLogged = NO;
        _window = window;
        _arcadeView = view;
        _timer = nil;
    }
    return self;
}

- (void)startLoop {
    _timer = [NSTimer timerWithTimeInterval:(1.0 / 60.0)
                                     target:self
                                   selector:@selector(onTick:)
                                   userInfo:nil
                                    repeats:YES];
    [[NSRunLoop mainRunLoop] addTimer:_timer forMode:NSRunLoopCommonModes];
}

- (void)onTick:(NSTimer *)timer {
    (void)timer;
    int64_t input = [_arcadeView currentInputMask];
    int64_t ret = 0;
    if (anc_step_frame(&_ctx, _tick, input, &ret)) {
        _trapLogged = NO;
        uint64_t fuel_used = (_ctx.fuel <= ANC_MAX_FUEL) ? (ANC_MAX_FUEL - _ctx.fuel) : 0ULL;
        NSString *title = [NSString stringWithFormat:@"%s | return=%lld | fuel=%llu",
                                                     ANC_WINDOW_TITLE,
                                                     (long long)ret,
                                                     (unsigned long long)fuel_used];
        [_window setTitle:title];
        _tick = (int64_t)((uint64_t)_tick + 1ULL);
    } else {
        if (!_trapLogged) {
            fprintf(
                stderr,
                "Runtime trap on tick %lld: %s\n",
                (long long)_tick,
                anc_trap_name(_ctx.trap_kind)
            );
            _trapLogged = YES;
        }
        NSString *title = [NSString stringWithFormat:@"%s | trap on tick %lld: %s",
                                                     ANC_WINDOW_TITLE,
                                                     (long long)_tick,
                                                     anc_trap_name(_ctx.trap_kind)];
        [_window setTitle:title];
    }
    [_arcadeView setNeedsDisplay:YES];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    (void)sender;
    return YES;
}

- (void)windowDidResignKey:(NSNotification *)notification {
    (void)notification;
    [_arcadeView clearKeys];
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    (void)notification;
    if (_timer != nil) {
        [_timer invalidate];
        _timer = nil;
    }
    free(_ctx.buffers);
    _ctx.buffers = NULL;
}

@end

static int anc_run_gui(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSMenu *menubar = [[NSMenu alloc] init];
        NSMenuItem *appMenuItem = [[NSMenuItem alloc] init];
        [menubar addItem:appMenuItem];
        [NSApp setMainMenu:menubar];

        NSMenu *appMenu = [[NSMenu alloc] init];
        NSMenuItem *quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit"
                                                          action:@selector(terminate:)
                                                   keyEquivalent:@"q"];
        [appMenu addItem:quitItem];
        [appMenuItem setSubmenu:appMenu];

        NSRect frame = NSMakeRect(0, 0, ANC_SCREEN_W * 2, ANC_SCREEN_H * 2);
        NSWindowStyleMask style = NSWindowStyleMaskTitled |
                                  NSWindowStyleMaskClosable |
                                  NSWindowStyleMaskMiniaturizable |
                                  NSWindowStyleMaskResizable;
        NSWindow *window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:style
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        [window setTitle:[NSString stringWithUTF8String:ANC_WINDOW_TITLE]];
        [window center];

        AncArcadeView *view = [[AncArcadeView alloc] initWithFrame:frame];
        [window setContentView:view];

        AncAppDelegate *delegate = [[AncAppDelegate alloc] initWithWindow:window view:view];
        [NSApp setDelegate:delegate];
        [window setDelegate:delegate];

        [window makeKeyAndOrderFront:nil];
        [window makeFirstResponder:view];
        [NSApp activateIgnoringOtherApps:YES];

        [delegate startLoop];
        [NSApp run];
    }
    return 0;
}

#else

static int anc_run_gui(void) {
    fprintf(
        stderr,
        "Standalone GUI window is currently supported on macOS; "
        "set ANC_HEADLESS_FRAMES=<N> for headless execution.\n"
    );
    return 1;
}

#endif

int main(void) {
    const char *headless_frames = getenv("ANC_HEADLESS_FRAMES");
    if (headless_frames != NULL && *headless_frames != '\0') {
        return anc_run_headless(headless_frames);
    }
    return anc_run_gui();
}
