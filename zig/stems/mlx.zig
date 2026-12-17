//! The part of mlx-c (Apple's C API for MLX) the stem separator uses,
//! declared by hand: every mlx-c handle is a struct around one pointer.
//! A `Ctx` owns the arrays it makes and frees them together; MLX's graph keeps
//! its own references, so freeing a handle before evaluation is safe.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Array = extern struct { ctx: ?*anyopaque = null };
pub const Stream = extern struct { ctx: ?*anyopaque = null };
pub const VecArray = extern struct { ctx: ?*anyopaque = null };
pub const Closure = extern struct { ctx: ?*anyopaque = null };
const Device = extern struct { ctx: ?*anyopaque = null };

pub const Dtype = enum(c_int) { bool, uint8, uint16, uint32, uint64, int8, int16, int32, int64, float16, float32, float64, bfloat16, complex64 };
const fft_norm_backward: c_int = 0;

extern fn mlx_array_new() Array;
extern fn mlx_array_free(a: Array) c_int;
extern fn mlx_array_new_float32(v: f32) Array;
extern fn mlx_array_new_complex(re: f32, im: f32) Array;
extern fn mlx_array_new_data(data: *const anyopaque, shape: [*]const c_int, dim: c_int, dtype: Dtype) Array;
extern fn mlx_array_ndim(a: Array) usize;
extern fn mlx_array_shape(a: Array) [*]const c_int;
extern fn mlx_array_size(a: Array) usize;
extern fn mlx_array_dtype(a: Array) Dtype;
extern fn mlx_array_data_float32(a: Array) ?[*]const f32;
extern fn mlx_default_gpu_stream_new() Stream;
extern fn mlx_default_cpu_stream_new() Stream;
extern fn mlx_device_new_type(t: c_int, index: c_int) Device;
extern fn mlx_set_default_device(d: Device) c_int;
extern fn mlx_device_is_available(avail: *bool, d: Device) c_int;
extern fn mlx_device_free(d: Device) c_int;
extern fn mlx_disable_compile() c_int;
extern fn mlx_stream_free(s: Stream) c_int;
extern fn mlx_vector_array_new() VecArray;
extern fn mlx_vector_array_new_data(data: [*]const Array, n: usize) VecArray;
extern fn mlx_vector_array_free(v: VecArray) c_int;
extern fn mlx_vector_array_get(res: *Array, v: VecArray, i: usize) c_int;
extern fn mlx_vector_array_set_value(v: *VecArray, a: Array) c_int;
extern fn mlx_eval(v: VecArray) c_int;
extern fn mlx_async_eval(v: VecArray) c_int;
extern fn mlx_set_error_handler(h: *const fn ([*:0]const u8, ?*anyopaque) callconv(.c) void, data: ?*anyopaque, dtor: ?*const fn (?*anyopaque) callconv(.c) void) void;
extern fn mlx_get_peak_memory(res: *usize) c_int;
extern fn mlx_reset_peak_memory() c_int;
extern fn mlx_clear_cache() c_int;
extern fn mlx_set_cache_limit(res: *usize, limit: usize) c_int;
extern fn mlx_compile(res: *Closure, fun: Closure, shapeless: bool) c_int;
extern fn mlx_closure_new_func_payload(fun: *const fn (*VecArray, VecArray, ?*anyopaque) callconv(.c) c_int, payload: ?*anyopaque, dtor: ?*const fn (?*anyopaque) callconv(.c) void) Closure;
extern fn mlx_closure_apply(res: *VecArray, cls: Closure, input: VecArray) c_int;
extern fn mlx_closure_free(cls: Closure) c_int;

extern fn mlx_add(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_subtract(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_multiply(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_divide(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_erf(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_sigmoid(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_reshape(r: *Array, a: Array, shape: [*]const c_int, n: usize, s: Stream) c_int;
extern fn mlx_transpose_axes(r: *Array, a: Array, axes: [*]const c_int, n: usize, s: Stream) c_int;
extern fn mlx_slice(r: *Array, a: Array, start: [*]const c_int, n0: usize, stop: [*]const c_int, n1: usize, strides: [*]const c_int, n2: usize, s: Stream) c_int;
extern fn mlx_pad(r: *Array, a: Array, axes: [*]const c_int, n0: usize, lo: [*]const c_int, n1: usize, hi: [*]const c_int, n2: usize, value: Array, mode: [*:0]const u8, s: Stream) c_int;
extern fn mlx_concatenate_axis(r: *Array, arrays: VecArray, axis: c_int, s: Stream) c_int;
extern fn mlx_stack_axis(r: *Array, arrays: VecArray, axis: c_int, s: Stream) c_int;
extern fn mlx_split(r: *VecArray, a: Array, n: c_int, axis: c_int, s: Stream) c_int;
extern fn mlx_conv1d(r: *Array, x: Array, w: Array, stride: c_int, padding: c_int, dilation: c_int, groups: c_int, s: Stream) c_int;
extern fn mlx_conv2d(r: *Array, x: Array, w: Array, s0: c_int, s1: c_int, p0: c_int, p1: c_int, d0: c_int, d1: c_int, groups: c_int, s: Stream) c_int;
extern fn mlx_addmm(r: *Array, c: Array, a: Array, b: Array, alpha: f32, beta: f32, s: Stream) c_int;
extern fn mlx_mean_axes(r: *Array, a: Array, axes: [*]const c_int, n: usize, keepdims: bool, s: Stream) c_int;
extern fn mlx_std_axes(r: *Array, a: Array, axes: [*]const c_int, n: usize, keepdims: bool, ddof: c_int, s: Stream) c_int;
extern fn mlx_astype(r: *Array, a: Array, dtype: Dtype, s: Stream) c_int;
extern fn mlx_contiguous(r: *Array, a: Array, allow_col_major: bool, s: Stream) c_int;
extern fn mlx_take_axis(r: *Array, a: Array, indices: Array, axis: c_int, s: Stream) c_int;
extern fn mlx_real(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_imag(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_as_strided(r: *Array, a: Array, shape: [*]const c_int, n0: usize, strides: [*]const i64, n1: usize, offset: usize, s: Stream) c_int;
extern fn mlx_fast_layer_norm(r: *Array, x: Array, w: Array, b: Array, eps: f32, s: Stream) c_int;
const window = @import("build_options").mlx_window;
// Homebrew's mlx-c 0.8.0_2 takes a window_size (-1 = none) after scale; the 0.8.0 built here does not.
const sdpa = if (window) struct {
    extern fn mlx_fast_scaled_dot_product_attention(r: *Array, q: Array, k: Array, v: Array, scale: f32, window_size: c_int, mask_mode: [*:0]const u8, mask: Array, sinks: Array, force_fused: bool, s: Stream) c_int;
} else struct {
    extern fn mlx_fast_scaled_dot_product_attention(r: *Array, q: Array, k: Array, v: Array, scale: f32, mask_mode: [*:0]const u8, mask: Array, sinks: Array, force_fused: bool, s: Stream) c_int;
};
extern fn mlx_fft_rfft(r: *Array, a: Array, n: c_int, axis: c_int, norm: c_int, s: Stream) c_int;
extern fn mlx_fft_irfft(r: *Array, a: Array, n: c_int, axis: c_int, norm: c_int, s: Stream) c_int;
extern fn mlx_matmul(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_maximum(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_minimum(r: *Array, a: Array, b: Array, s: Stream) c_int;
extern fn mlx_exp(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_max_axes(r: *Array, a: Array, axes: [*]const c_int, n: usize, keepdims: bool, s: Stream) c_int;
extern fn mlx_sum_axes(r: *Array, a: Array, axes: [*]const c_int, n: usize, keepdims: bool, s: Stream) c_int;
extern fn mlx_softmax_axis(r: *Array, a: Array, axis: c_int, precise: bool, s: Stream) c_int;
extern fn mlx_sqrt(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_log1p(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_log10(r: *Array, a: Array, s: Stream) c_int;
extern fn mlx_broadcast_to(r: *Array, a: Array, shape: [*]const c_int, n: usize, s: Stream) c_int;
extern fn mlx_fast_rms_norm(r: *Array, x: Array, w: Array, eps: f32, s: Stream) c_int;
const OptionalFloat = extern struct { value: f32, has_value: bool };
extern fn mlx_fast_rope(r: *Array, x: Array, dims: c_int, traditional: bool, base: OptionalFloat, scale: f32, offset: c_int, freqs: Array, s: Stream) c_int;

pub const Error = error{Mlx} || Allocator.Error;

var err_buf: [1024]u8 = undefined;
var err_len: usize = 0;

fn onError(msg: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    const m = std.mem.span(msg);
    err_len = @min(m.len, err_buf.len);
    @memcpy(err_buf[0..err_len], m[0..err_len]);
}

/// MLX reports errors through a handler that exits by default; keep the
/// message instead and return error.Mlx.
pub fn init() void {
    mlx_set_error_handler(onError, null, null);
    // On the CPU, compiling runs a C++ compiler at first use and gains nothing.
    if (onCpu()) _ = mlx_disable_compile();
}

/// How much MLX keeps of the buffers it frees, for reuse; by default up to
/// its memory limit, 19-28 GB on a 48 GB Mac for a run of tracks.
pub fn limitCache(bytes: usize) void {
    var old: usize = 0;
    _ = mlx_set_cache_limit(&old, bytes);
}

pub fn lastError() []const u8 {
    return err_buf[0..err_len];
}

fn check(rc: c_int) Error!void {
    if (rc != 0) return error.Mlx;
}

pub fn shape(a: Array) []const c_int {
    return mlx_array_shape(a)[0..mlx_array_ndim(a)];
}

pub fn dim(a: Array, axis: i32) c_int {
    const s = shape(a);
    return s[if (axis < 0) s.len - @as(usize, @intCast(-axis)) else @intCast(axis)];
}

pub fn dtype(a: Array) Dtype {
    return mlx_array_dtype(a);
}

pub fn dataF32(a: Array) []const f32 {
    return (mlx_array_data_float32(a) orelse return &.{})[0..mlx_array_size(a)];
}

pub fn free(a: Array) void {
    _ = mlx_array_free(a);
}

pub fn eval(arrays: []const Array) Error!void {
    const v = mlx_vector_array_new_data(arrays.ptr, arrays.len);
    defer _ = mlx_vector_array_free(v);
    try check(mlx_eval(v));
}

pub fn asyncEval(arrays: []const Array) Error!void {
    const v = mlx_vector_array_new_data(arrays.ptr, arrays.len);
    defer _ = mlx_vector_array_free(v);
    try check(mlx_async_eval(v));
}

pub fn peakMemory() usize {
    var n: usize = 0;
    _ = mlx_get_peak_memory(&n);
    return n;
}

pub fn resetPeakMemory() void {
    _ = mlx_reset_peak_memory();
}

/// Gives back the buffers MLX keeps for reuse.
pub fn clearCache() void {
    _ = mlx_clear_cache();
}

/// One-input one-output function compiled by MLX (`mx.compile`): its graph is
/// traced once per input shape and its elementwise chains fused.
pub fn Compiled(comptime Payload: type, comptime f: fn (*Payload, *Ctx, Array) Error!Array) type {
    return struct {
        closure: Closure,

        const Self = @This();
        var trace_gpa: Allocator = undefined;

        fn call(res: *VecArray, input: VecArray, payload: ?*anyopaque) callconv(.c) c_int {
            var x = mlx_array_new();
            if (mlx_vector_array_get(&x, input, 0) != 0) return 1;
            defer _ = mlx_array_free(x);
            var ctx = Ctx.init(trace_gpa);
            defer ctx.deinit();
            const y = f(@ptrCast(@alignCast(payload.?)), &ctx, x) catch |err| {
                std.debug.print("tracing the compiled function: {t}: {s}\n", .{ err, lastError() });
                return 1;
            };
            return mlx_vector_array_set_value(res, y);
        }

        pub fn init(gpa: Allocator, payload: *Payload) Error!Self {
            trace_gpa = gpa;
            const raw = mlx_closure_new_func_payload(call, payload, null);
            defer _ = mlx_closure_free(raw);
            var compiled = Closure{};
            try check(mlx_compile(&compiled, raw, false));
            return .{ .closure = compiled };
        }

        pub fn deinit(self: Self) void {
            _ = mlx_closure_free(self.closure);
        }

        /// The output, owned by `ctx`.
        pub fn apply(self: Self, ctx: *Ctx, x: Array) Error!Array {
            const in = mlx_vector_array_new_data(@ptrCast(&x), 1);
            defer _ = mlx_vector_array_free(in);
            var out = mlx_vector_array_new();
            defer _ = mlx_vector_array_free(out);
            try check(mlx_closure_apply(&out, self.closure, in));
            var y = mlx_array_new();
            try check(mlx_vector_array_get(&y, out, 0));
            return ctx.keep(y);
        }
    };
}

/// The models run on MLX's CPU backend: with no GPU MLX can use (its Linux
/// build here), or SEYIR_DEVICE=cpu.
pub fn onCpu() bool {
    if (std.c.getenv("SEYIR_DEVICE")) |v| if (std.mem.eql(u8, std.mem.span(v), "cpu")) return true;
    const gpu = mlx_device_new_type(1, 0);
    defer _ = mlx_device_free(gpu);
    var avail = false;
    return mlx_device_is_available(&avail, gpu) != 0 or !avail;
}

pub const Ctx = struct {
    gpa: Allocator,
    s: Stream,
    owned: std.ArrayList(Array) = .empty,

    pub fn init(gpa: Allocator) Ctx {
        if (onCpu()) {
            _ = mlx_set_default_device(mlx_device_new_type(0, 0));
            return .{ .gpa = gpa, .s = mlx_default_cpu_stream_new() };
        }
        return .{ .gpa = gpa, .s = mlx_default_gpu_stream_new() };
    }

    pub fn deinit(ctx: *Ctx) void {
        ctx.release();
        ctx.owned.deinit(ctx.gpa);
        _ = mlx_stream_free(ctx.s);
    }

    /// Frees every array made since `init` or the last `release`.
    pub fn release(ctx: *Ctx) void {
        for (ctx.owned.items) |a| _ = mlx_array_free(a);
        ctx.owned.clearRetainingCapacity();
    }

    /// Frees every array but `a`, which stays owned. Call once a graph is
    /// built: MLX frees each intermediate buffer during evaluation only when no
    /// handle holds it.
    pub fn releaseAllBut(ctx: *Ctx, a: Array) void {
        ctx.releaseAllButThese(&.{a});
    }

    pub fn releaseAllButThese(ctx: *Ctx, keep_: []const Array) void {
        for (ctx.owned.items) |x| {
            for (keep_) |a| {
                if (x.ctx == a.ctx) break;
            } else _ = mlx_array_free(x);
        }
        ctx.owned.clearRetainingCapacity();
        for (keep_) |a| ctx.owned.appendAssumeCapacity(a);
    }

    /// Takes ownership of `a`.
    pub fn keep(ctx: *Ctx, a: Array) Error!Array {
        ctx.owned.append(ctx.gpa, a) catch |e| {
            _ = mlx_array_free(a);
            return e;
        };
        return a;
    }

    fn op(ctx: *Ctx, comptime f: anytype, args: anytype) Error!Array {
        var r = mlx_array_new();
        if (@call(.auto, f, .{&r} ++ args ++ .{ctx.s}) != 0) {
            _ = mlx_array_free(r);
            return error.Mlx;
        }
        return ctx.keep(r);
    }

    pub fn scalar(ctx: *Ctx, v: f32) Error!Array {
        return ctx.keep(mlx_array_new_float32(v));
    }

    /// A scalar of `like`'s type: a float32 scalar would promote half arrays.
    pub fn scalarLike(ctx: *Ctx, v: f32, like: Array) Error!Array {
        const t = mlx_array_dtype(like);
        const a = try ctx.scalar(v);
        return if (t == .float32) a else ctx.astype(a, t);
    }

    pub fn complexScalar(ctx: *Ctx, re: f32, im: f32) Error!Array {
        return ctx.keep(mlx_array_new_complex(re, im));
    }

    /// Copies `data`.
    pub fn fromSlice(ctx: *Ctx, comptime T: type, data: []const T, sh: []const c_int) Error!Array {
        const t: Dtype = switch (T) {
            f32 => .float32,
            i32 => .int32,
            else => @compileError("unsupported element type"),
        };
        return ctx.keep(mlx_array_new_data(data.ptr, sh.ptr, @intCast(sh.len), t));
    }

    /// Copies `bytes`, little-endian elements of type `t` in C order.
    pub fn fromBytes(ctx: *Ctx, t: Dtype, bytes: []const u8, sh: []const c_int) Error!Array {
        return ctx.keep(mlx_array_new_data(bytes.ptr, sh.ptr, @intCast(sh.len), t));
    }

    pub fn add(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_add, .{ a, b });
    }
    pub fn sub(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_subtract, .{ a, b });
    }
    pub fn mul(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_multiply, .{ a, b });
    }
    pub fn div(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_divide, .{ a, b });
    }
    pub fn erf(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_erf, .{a});
    }
    pub fn sigmoid(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_sigmoid, .{a});
    }
    pub fn real(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_real, .{a});
    }
    pub fn imag(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_imag, .{a});
    }
    pub fn astype(ctx: *Ctx, a: Array, t: Dtype) Error!Array {
        return ctx.op(mlx_astype, .{ a, t });
    }
    pub fn reshape(ctx: *Ctx, a: Array, sh: []const c_int) Error!Array {
        return ctx.op(mlx_reshape, .{ a, sh.ptr, sh.len });
    }
    pub fn transpose(ctx: *Ctx, a: Array, axes: []const c_int) Error!Array {
        return ctx.op(mlx_transpose_axes, .{ a, axes.ptr, axes.len });
    }
    /// A row-major copy of a view.
    pub fn contiguous(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_contiguous, .{ a, false });
    }
    pub fn broadcastTo(ctx: *Ctx, a: Array, sh: []const c_int) Error!Array {
        return ctx.op(mlx_broadcast_to, .{ a, sh.ptr, sh.len });
    }
    pub fn mean(ctx: *Ctx, a: Array, axes: []const c_int) Error!Array {
        return ctx.op(mlx_mean_axes, .{ a, axes.ptr, axes.len, true });
    }
    /// Unbiased (ddof 1), as torch.std.
    pub fn stdDev(ctx: *Ctx, a: Array, axes: []const c_int) Error!Array {
        return ctx.op(mlx_std_axes, .{ a, axes.ptr, axes.len, true, @as(c_int, 1) });
    }
    pub fn take(ctx: *Ctx, a: Array, idx: Array, axis: c_int) Error!Array {
        return ctx.op(mlx_take_axis, .{ a, idx, axis });
    }
    pub fn asStrided(ctx: *Ctx, a: Array, sh: []const c_int, strides: []const i64, offset: usize) Error!Array {
        return ctx.op(mlx_as_strided, .{ a, sh.ptr, sh.len, strides.ptr, strides.len, offset });
    }
    pub fn conv1d(ctx: *Ctx, x: Array, w: Array, stride: c_int, pad: c_int, dil: c_int) Error!Array {
        return ctx.op(mlx_conv1d, .{ x, w, stride, pad, dil, @as(c_int, 1) });
    }
    pub fn conv2d(ctx: *Ctx, x: Array, w: Array, stride: [2]c_int, pad: [2]c_int) Error!Array {
        return ctx.op(mlx_conv2d, .{ x, w, stride[0], stride[1], pad[0], pad[1], @as(c_int, 1), @as(c_int, 1), @as(c_int, 1) });
    }
    /// Grouped and dilated: `w` is (O, kh, kw, I / groups).
    pub fn conv2dGroups(ctx: *Ctx, x: Array, w: Array, stride: [2]c_int, pad: [2]c_int, dil: [2]c_int, groups: c_int) Error!Array {
        return ctx.op(mlx_conv2d, .{ x, w, stride[0], stride[1], pad[0], pad[1], dil[0], dil[1], groups });
    }
    /// c + a @ b
    pub fn addmm(ctx: *Ctx, c: Array, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_addmm, .{ c, a, b, @as(f32, 1), @as(f32, 1) });
    }
    pub fn layerNorm(ctx: *Ctx, x: Array, w: ?Array, b: ?Array, eps: f32) Error!Array {
        return ctx.op(mlx_fast_layer_norm, .{ x, w orelse Array{}, b orelse Array{}, eps });
    }
    pub fn attention(ctx: *Ctx, q: Array, k: Array, v: Array, scale: f32) Error!Array {
        const f = sdpa.mlx_fast_scaled_dot_product_attention;
        return if (window) ctx.op(f, .{ q, k, v, scale, @as(c_int, -1), "", Array{}, Array{}, false }) else ctx.op(f, .{ q, k, v, scale, "", Array{}, Array{}, false });
    }
    pub fn rfft(ctx: *Ctx, a: Array, n: c_int, axis: c_int) Error!Array {
        return ctx.op(mlx_fft_rfft, .{ a, n, axis, fft_norm_backward });
    }
    pub fn irfft(ctx: *Ctx, a: Array, n: c_int, axis: c_int) Error!Array {
        return ctx.op(mlx_fft_irfft, .{ a, n, axis, fft_norm_backward });
    }
    pub fn matmul(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_matmul, .{ a, b });
    }
    pub fn maximum(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_maximum, .{ a, b });
    }
    pub fn minimum(ctx: *Ctx, a: Array, b: Array) Error!Array {
        return ctx.op(mlx_minimum, .{ a, b });
    }
    pub fn exp(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_exp, .{a});
    }
    pub fn max(ctx: *Ctx, a: Array, axes: []const c_int) Error!Array {
        return ctx.op(mlx_max_axes, .{ a, axes.ptr, axes.len, false });
    }
    pub fn sum(ctx: *Ctx, a: Array, axes: []const c_int) Error!Array {
        return ctx.op(mlx_sum_axes, .{ a, axes.ptr, axes.len, false });
    }
    pub fn softmax(ctx: *Ctx, a: Array, axis: c_int) Error!Array {
        return ctx.op(mlx_softmax_axis, .{ a, axis, true });
    }
    pub fn sqrt(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_sqrt, .{a});
    }
    pub fn log1p(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_log1p, .{a});
    }
    pub fn log10(ctx: *Ctx, a: Array) Error!Array {
        return ctx.op(mlx_log10, .{a});
    }
    /// x / sqrt(mean(x², last axis) + eps) * w
    pub fn rmsNorm(ctx: *Ctx, x: Array, w: Array, eps: f32) Error!Array {
        return ctx.op(mlx_fast_rms_norm, .{ x, w, eps });
    }
    /// Rotary embedding of the last axis over the second to last, positions
    /// from 0; `traditional` rotates adjacent pairs rather than halves.
    pub fn rope(ctx: *Ctx, x: Array, dims: c_int, traditional: bool, base: f32) Error!Array {
        return ctx.op(mlx_fast_rope, .{ x, dims, traditional, OptionalFloat{ .value = base, .has_value = true }, @as(f32, 1), @as(c_int, 0), Array{} });
    }

    /// a[..., start:stop, ...] on one axis.
    pub fn sliceAxis(ctx: *Ctx, a: Array, axis: i32, start: c_int, stop: c_int) Error!Array {
        const sh = shape(a);
        var lo: [8]c_int = @splat(0);
        var hi: [8]c_int = undefined;
        const one: [8]c_int = @splat(1);
        @memcpy(hi[0..sh.len], sh);
        const ax: usize = if (axis < 0) sh.len - @as(usize, @intCast(-axis)) else @intCast(axis);
        lo[ax] = start;
        hi[ax] = stop;
        return ctx.op(mlx_slice, .{ a, &lo, sh.len, &hi, sh.len, &one, sh.len });
    }

    /// Zero padding on one axis.
    pub fn padAxis(ctx: *Ctx, a: Array, axis: i32, lo: c_int, hi: c_int) Error!Array {
        const ax: c_int = if (axis < 0) @as(c_int, @intCast(mlx_array_ndim(a))) + axis else axis;
        return ctx.op(mlx_pad, .{ a, @as([*]const c_int, @ptrCast(&ax)), @as(usize, 1), @as([*]const c_int, @ptrCast(&lo)), @as(usize, 1), @as([*]const c_int, @ptrCast(&hi)), @as(usize, 1), try ctx.scalar(0), "constant" });
    }

    pub fn concat(ctx: *Ctx, arrays: []const Array, axis: c_int) Error!Array {
        const v = mlx_vector_array_new_data(arrays.ptr, arrays.len);
        defer _ = mlx_vector_array_free(v);
        return ctx.op(mlx_concatenate_axis, .{ v, axis });
    }

    pub fn stack(ctx: *Ctx, arrays: []const Array, axis: c_int) Error!Array {
        const v = mlx_vector_array_new_data(arrays.ptr, arrays.len);
        defer _ = mlx_vector_array_free(v);
        return ctx.op(mlx_stack_axis, .{ v, axis });
    }

    /// The two halves of `a` along `axis`.
    pub fn halves(ctx: *Ctx, a: Array, axis: c_int) Error![2]Array {
        var v = mlx_vector_array_new();
        defer _ = mlx_vector_array_free(v);
        try check(mlx_split(&v, a, 2, axis, ctx.s));
        var out: [2]Array = undefined;
        for (&out, 0..) |*o, i| {
            o.* = mlx_array_new();
            try check(mlx_vector_array_get(o, v, i));
            _ = try ctx.keep(o.*);
        }
        return out;
    }
};
