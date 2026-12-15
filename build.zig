// Zig port of the seyir engine, beside the Rust crates. See zig/README.md.

const std = @import("std");
const bundle_ffmpeg = @import("zig/bundle/ffmpeg.zig");
const bundle_mlx = @import("zig/bundle/mlx.zig");
const version = @import("build.zig.zon").version;

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const seyir = b.addModule("seyir", .{
        .root_source_file = b.path("zig/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    addPffft(b, seyir);
    addSoxr(b, seyir);
    addMiniaudio(b, seyir);
    addConfig(b, seyir, false);

    const test_step = b.step("test", "Run the unit tests");
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = seyir })).step);
    // The weight readers, MAEST's windows and EffNet's front end are plain Zig; the rest of zig/stems needs MLX.
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/torch.zig"), .target = target }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/safetensors.zig"), .target = target }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/maest.zig"), .target = target }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/allin1.zig"), .target = target }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/onnx.zig"), .target = target }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/effnet.zig"), .target = target, .imports = &.{.{ .name = "seyir", .module = seyir }} }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/effnet_ort.zig"), .target = target, .imports = &.{.{ .name = "seyir", .module = seyir }} }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/stems/lite.zig"), .target = target, .imports = &.{.{ .name = "seyir", .module = seyir }} }) })).step);

    const fast = fastModule(b, target);
    const bench = b.addExecutable(.{
        .name = "seyir-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/bench.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "seyir", .module = fast }},
        }),
    });
    const run = b.addRunArtifact(bench);
    run.setCwd(b.path("."));
    run.addArg(".zig-cache/bench");
    run.has_side_effects = true;
    b.step("bench", "Time track loading and mixing").dependOn(&run.step);

    const mixcheck = b.addExecutable(.{
        .name = "seyir-mixcheck",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/mixcheck.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "seyir", .module = fast }},
        }),
    });
    b.step("mixcheck", "Build zig-out/bin/seyir-mixcheck: an armed mix from A to B rendered offline").dependOn(&b.addInstallArtifact(mixcheck, .{}).step);

    const play = b.addExecutable(.{ .name = "seyir-play", .root_module = appModule(b, "zig/play.zig", target, fast) });
    b.installArtifact(play);
    const run_play = b.addRunArtifact(play);
    run_play.addPassthruArgs();
    b.step("play", "Play a file: zig build play -- [options] FILE").dependOn(&run_play.step);

    const eval = b.addExecutable(.{ .name = "seyir-eval", .root_module = appModule(b, "zig/eval.zig", target, fast) });
    b.step("eval", "Build seyir-eval (analysis of files as TSV)").dependOn(&b.addInstallArtifact(eval, .{}).step);

    const host_mod = appModule(b, "zig/main.zig", target, fast);
    addHost(b, host_mod);
    const host = b.addExecutable(.{ .name = "seyir", .root_module = host_mod });
    b.installArtifact(host);
    const run_host = b.addRunArtifact(host);
    run_host.addPassthruArgs();
    b.step("run", "Run the engine host: zig build run -- [options]").dependOn(&run_host.step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host_mod })).step);

    // How fast the CPU stem model runs here, nothing else needed.
    {
        const fft_mod = b.createModule(.{ .root_source_file = b.path("zig/fft_root.zig"), .target = target, .optimize = .ReleaseFast });
        addPffft(b, fft_mod);
        const lite_bench = b.addExecutable(.{ .name = "seyir-lite-bench", .root_module = b.createModule(.{
            .root_source_file = b.path("zig/stems/lite_bench.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .strip = true,
            .imports = &.{.{ .name = "seyir", .module = fft_mod }},
        }) });
        b.step("lite-bench", "Build seyir-lite-bench: the CPU stem model's speed on one core").dependOn(&b.addInstallArtifact(lite_bench, .{}).step);
    }

    // The analysis tools: on MLX (Apple's GPU, the CPU on Linux, or NVIDIA's
    // GPU with an mlx-c built for CUDA) and on ONNX Runtime everywhere
    // (zig/stems/engine.zig).
    const mlx_prefix = b.option([]const u8, "mlx", "mlx-c install prefix (default /opt/homebrew on macOS; on Linux one built for CUDA, say, else MLX for the CPU is built here; on Windows, ONNX Runtime alone without it)");
    const levels = b.option(bool, "levels", "x86-64 Linux: the tools once a CPU level, in bin/x86-64-v2, -v3 and -v4; seyir starts the highest this CPU runs") orelse false;
    const tools_step = b.step("tools", "Build the five analysis tools");
    if (levels and target.result.cpu.arch == .x86_64 and target.result.os.tag == .linux) {
        for (x86_levels) |l| {
            var query = target.query;
            query.cpu_model = .{ .explicit = l.model };
            const t = b.resolveTargetQuery(query);
            addTools(b, t, fastModule(b, t), mlx_prefix, tools_step, b.fmt("bin/{s}", .{l.dir}));
        }
    } else addTools(b, target, fast, mlx_prefix, tools_step, null);

    if (target.result.os.tag == .macos or target.result.os.tag == .linux) addBundle(b, target);
}

/// Always ReleaseFast, whatever -Doptimize says.
fn fastModule(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/root.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    addPffft(b, mod);
    addSoxr(b, mod);
    addMiniaudio(b, mod);
    addConfig(b, mod, false);
    return mod;
}

const tools = [_]struct { name: []const u8, root: []const u8, step: []const u8, about: []const u8 }{
    .{ .name = "seyir-stems", .root = "zig/stems/main.zig", .step = "stems", .about = "Build seyir-stems, SCNet Roformer stems" },
    .{ .name = "seyir-beats", .root = "zig/stems/beats.zig", .step = "beats", .about = "Build seyir-beats, Beat This! beats and downbeats" },
    .{ .name = "seyir-styles", .root = "zig/stems/styles.zig", .step = "styles", .about = "Build seyir-styles, MAEST music styles" },
    .{ .name = "seyir-sections", .root = "zig/stems/sections.zig", .step = "sections", .about = "Build seyir-sections, All-In-One song sections" },
    .{ .name = "seyir-moods", .root = "zig/stems/moods.zig", .step = "moods", .about = "Build seyir-moods, EffNet-Discogs vocals, timbre and moods" },
};

/// The folders of -Dlevels, as zig/main.zig looks for them.
const x86_levels = [_]struct { dir: []const u8, model: *const std.Target.Cpu.Model }{
    .{ .dir = "x86-64-v2", .model = &std.Target.x86.cpu.x86_64_v2 },
    .{ .dir = "x86-64-v3", .model = &std.Target.x86.cpu.x86_64_v3 },
    .{ .dir = "x86-64-v4", .model = &std.Target.x86.cpu.x86_64_v4 },
};

/// The five tools for `target`, in `dir` (else bin/, with a step each).
fn addTools(b: *std.Build, target: std.Build.ResolvedTarget, seyir: *std.Build.Module, mlx_prefix: ?[]const u8, tools_step: *std.Build.Step, dir: ?[]const u8) void {
    const os = target.result.os.tag;
    const mlx_cpu = if (os == .linux and mlx_prefix == null) mlxCpu(b, target) else null;
    const with_mlx = os == .macos or mlx_prefix != null or mlx_cpu != null;
    const options = b.addOptions();
    options.addOption(bool, "mlx", with_mlx);
    options.addOption(bool, "mlx_cpu", mlx_cpu != null);
    options.addOption(bool, "mlx_window", mlx_cpu == null and with_mlx and mlxWindow(b, mlx_prefix orelse "/opt/homebrew"));
    for (tools) |t| {
        const mod = b.createModule(.{
            .root_source_file = b.path(t.root),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{ .{ .name = "seyir", .module = seyir }, .{ .name = "build_options", .module = options.createModule() } },
            .link_libc = true,
        });
        if (mlx_cpu) |lib| {
            mod.linkLibrary(lib);
            mod.link_libcpp = true;
        } else if (with_mlx) {
            mod.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib", .{mlx_prefix orelse "/opt/homebrew"}) });
            mod.linkSystemLibrary("mlxc", .{});
        }
        const exe = b.addExecutable(.{ .name = t.name, .root_module = mod });
        const install = b.addInstallArtifact(exe, if (dir) |d| .{ .dest_dir = .{ .override = .{ .custom = d } } } else .{});
        if (dir == null) b.step(t.step, t.about).dependOn(&install.step);
        tools_step.dependOn(&install.step);
    }
}

/// Whether the mlx-c at `prefix` takes attention's window_size, as Homebrew's
/// 0.8.0_2 does and the 0.8.0 built here (build.zig.zon) does not.
fn mlxWindow(b: *std.Build, prefix: []const u8) bool {
    const h = std.Io.Dir.cwd().readFileAlloc(b.graph.io, b.fmt("{s}/include/mlx/c/fast.h", .{prefix}), b.allocator, .limited(1 << 20)) catch return false;
    return std.mem.indexOf(u8, h, "int window_size") != null;
}

/// MLX on the CPU, built here (zig/bundle/mlx.zig); null until fetched.
fn mlxCpu(b: *std.Build, target: std.Build.ResolvedTarget) ?*std.Build.Step.Compile {
    const deps: [4]?*std.Build.Dependency = .{ b.lazyDependency("mlx", .{}), b.lazyDependency("mlx_c", .{}), b.lazyDependency("json", .{}), b.lazyDependency("fmt", .{}) };
    for (deps) |d| if (d == null) return null;
    return bundle_mlx.buildCpu(b, target, .{ .mlx = deps[0].?, .mlx_c = deps[1].?, .json = deps[2].?, .fmt = deps[3].? }, false);
}

/// One binary, zig-out/bundle/seyir: the host with its tools as subcommands,
/// their weights, MLX and FFmpeg built in, from source (zig/bundle/). On
/// Linux, MLX for the CPU, for the CPU it is built for (native unless
/// -Dcpu), and OpenBLAS linked in from the system's static library.
/// The bundle's oldest macOS: MLX's Metal kernels need its SDK, and native
/// would be the building Mac's own.
const mac_min: std.SemanticVersion = .{ .major = 26, .minor = 0, .patch = 0 };

fn addBundle(b: *std.Build, native: std.Build.ResolvedTarget) void {
    const mac = native.result.os.tag == .macos;
    // M1 baseline: the one binary runs on every Apple silicon Mac.
    var query = native.query;
    if (mac) {
        query.cpu_model = .{ .explicit = &std.Target.aarch64.cpu.apple_m1 };
        query.os_version_min = .{ .semver = mac_min };
    }
    const target = b.resolveTargetQuery(query);
    const step = b.step("bundle", if (mac) "Build seyir as one binary (needs Xcode's Metal compiler)" else "Build seyir as one binary (needs a static OpenBLAS: libopenblas-dev, or openblas-static)");
    const home = b.graph.environ_map.get("HOME") orelse "";
    const weights = b.option([]const u8, "weights", "the tools' weights (default ~/.cache/seyir, then ~/.cache/torch/hub/checkpoints)") orelse b.fmt("{s}/.cache/seyir", .{home});
    const openblas_option = if (mac) null else b.option([]const u8, "openblas", "the bundle's static OpenBLAS on Linux (default: the system's libopenblas.a)");
    // A set oldest macOS is not native, so Zig leaves the SDK to us.
    var sdk: ?[]const u8 = null;
    if (mac) sdk = std.zig.system.darwin.getSdk(b.allocator, b.graph.io, &target.result) orelse {
        step.dependOn(&b.addFail("bundle: no macOS SDK: xcode-select --install").step);
        return;
    };
    const ffmpeg_dep = b.lazyDependency("ffmpeg", .{});
    const deps: [5]?*std.Build.Dependency = .{ b.lazyDependency("mlx", .{}), b.lazyDependency("mlx_c", .{}), if (mac) b.lazyDependency("metal_cpp", .{}) else null, b.lazyDependency("json", .{}), b.lazyDependency("fmt", .{}) };
    for (deps, 0..) |d, i| if (d == null and (mac or i != 2)) return;
    var openblas: ?[]const u8 = null;
    if (!mac) {
        openblas = openblas_option orelse staticOpenblas(b, target) orelse {
            step.dependOn(&b.addFail("bundle: no static OpenBLAS (libopenblas.a): sudo apt install libopenblas-dev (Fedora: openblas-static), or -Dopenblas=PATH").step);
            return;
        };
    }

    const seyir = b.createModule(.{ .root_source_file = b.path("zig/root.zig"), .target = target, .optimize = .ReleaseFast });
    addPffft(b, seyir);
    addSoxr(b, seyir);
    addMiniaudio(b, seyir);
    addConfig(b, seyir, true);
    const ffmpeg = bundle_ffmpeg.library(b, target, ffmpeg_dep orelse return);
    seyir.linkLibrary(ffmpeg);

    const mod = appModule(b, "zig/bundle.zig", target, seyir);
    if (sdk) |s| for ([_]*std.Build.Module{ seyir, ffmpeg.root_module, mod }) |m| useSdk(b, m, s);
    const bundle_options = b.addOptions();
    bundle_options.addOption(bool, "mlx", true);
    bundle_options.addOption(bool, "mlx_cpu", !mac);
    bundle_options.addOption(bool, "mlx_window", false);
    mod.addImport("build_options", bundle_options.createModule());
    addHost(b, mod);
    mod.link_libcpp = true;
    if (mac) {
        const mlx = bundle_mlx.build(b, target, .{ .mlx = deps[0].?, .mlx_c = deps[1].?, .metal_cpp = deps[2].?, .json = deps[3].?, .fmt = deps[4].? });
        useSdk(b, mlx.lib.root_module, sdk.?);
        for (mlx.includes) |p| mod.addIncludePath(p);
        mod.addCSourceFile(.{ .file = b.path("zig/bundle/metallib.cpp"), .flags = &.{"-std=c++20"} });
        mod.linkLibrary(mlx.lib);
        mod.addAnonymousImport("mlx.metallib", .{ .root_source_file = mlx.metallib });
    } else {
        mod.linkLibrary(bundle_mlx.buildCpu(b, target, .{ .mlx = deps[0].?, .mlx_c = deps[1].?, .json = deps[3].?, .fmt = deps[4].? }, true));
        mod.addObjectFile(.{ .cwd_relative = openblas.? });
    }

    // Mach-O names C symbols with a leading underscore, ELF without.
    const sym = if (mac) "_" else "";
    var asm_src: std.Io.Writer.Allocating = .init(b.allocator);
    var zig_src: std.Io.Writer.Allocating = .init(b.allocator);
    const a = &asm_src.writer;
    const z = &zig_src.writer;
    a.writeAll(if (mac) "\t.section __TEXT,__const\n" else "\t.section .rodata\n") catch @panic("OOM");
    z.writeAll("const std = @import(\"std\");\n") catch @panic("OOM");
    var table: std.Io.Writer.Allocating = .init(b.allocator);
    for (bundled_files, 0..) |name, i| {
        const path = found: {
            for ([_][]const u8{ weights, b.fmt("{s}/.cache/torch/hub/checkpoints", .{home}) }) |dir| {
                const p = b.fmt("{s}/{s}", .{ dir, name });
                if (std.Io.Dir.cwd().access(b.graph.io, p, .{})) |_| break :found p else |_| {}
            }
            step.dependOn(&b.addFail(b.fmt("bundle: no {s} in {s} or ~/.cache/torch/hub/checkpoints", .{ name, weights })).step);
            return;
        };
        a.print("\t.p2align 14\n\t.globl {s}seyir_file_{d}\n{s}seyir_file_{d}:\n\t.incbin \"{s}\"\n\t.globl {s}seyir_file_{d}_end\n{s}seyir_file_{d}_end:\n", .{ sym, i, sym, i, path, sym, i, sym, i }) catch @panic("OOM");
        z.print("extern const seyir_file_{d}: u8;\nextern const seyir_file_{d}_end: u8;\n", .{ i, i }) catch @panic("OOM");
        table.writer.print("    .{{ \"{s}\", &seyir_file_{d}, &seyir_file_{d}_end }},\n", .{ name, i, i }) catch @panic("OOM");
    }
    z.print(
        \\const files = [_]struct {{ []const u8, *const u8, *const u8 }}{{
        \\{s}}};
        \\
        \\pub fn get(name: []const u8) ?[]align(64) const u8 {{
        \\    for (files) |f| if (std.mem.eql(u8, f[0], name)) {{
        \\        const start: [*]align(64) const u8 = @ptrCast(@alignCast(f[1]));
        \\        return start[0 .. @intFromPtr(f[2]) - @intFromPtr(f[1])];
        \\    }};
        \\    return null;
        \\}}
        \\
    , .{table.written()}) catch @panic("OOM");
    const wf = b.addWriteFiles();
    mod.addAssemblyFile(wf.add("weights.S", asm_src.written()));
    mod.addImport("weights", b.createModule(.{ .root_source_file = wf.add("weights.zig", zig_src.written()), .target = target, .optimize = .ReleaseFast }));

    const exe = b.addExecutable(.{ .name = "seyir", .root_module = mod });
    step.dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "bundle" } } }).step);
    if (!mac) return;
    mod.linkFramework("AppKit", .{});
    mod.linkSystemLibrary("objc", .{});
    addApp(b, exe);
}

/// The macOS SDK's headers, frameworks and libraries, for `mod`.
fn useSdk(b: *std.Build, mod: *std.Build.Module, sdk: []const u8) void {
    mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr/include" }) });
    mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "System/Library/Frameworks" }) });
    mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr/lib" }) });
}

/// The system's static OpenBLAS for `target`.
fn staticOpenblas(b: *std.Build, target: std.Build.ResolvedTarget) ?[]const u8 {
    const triple = b.fmt("{t}-linux-gnu", .{target.result.cpu.arch});
    for ([_][]const u8{
        b.fmt("/usr/lib/{s}/openblas-pthread/libopenblas.a", .{triple}), // Debian, Ubuntu
        b.fmt("/usr/lib/{s}/libopenblas.a", .{triple}),
        "/usr/lib64/libopenblas.a", // Fedora
        "/usr/lib/libopenblas.a",
        "/usr/local/lib/libopenblas.a",
    }) |p| if (std.Io.Dir.cwd().access(b.graph.io, p, .{})) |_| return p else |_| {};
    return null;
}

/// zig-out/seyir.app: the one binary as a Mac app (zig/app.zig), signed ad
/// hoc unless -Dsign names an identity of the keychain's.
fn addApp(b: *std.Build, exe: *std.Build.Step.Compile) void {
    const step = b.step("app", "Build seyir.app, the one binary as a Mac app");
    const sign = b.option([]const u8, "sign", "codesign identity for seyir.app (default: ad hoc)") orelse "-";
    const contents = "seyir.app/Contents";
    const plist = b.addWriteFiles().add("Info.plist", b.fmt(
        \\<?xml version="1.0" encoding="UTF-8"?>
        \\<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        \\<plist version="1.0">
        \\<dict>
        \\  <key>CFBundleName</key><string>seyir</string>
        \\  <key>CFBundleIdentifier</key><string>com.kannonski.seyir</string>
        \\  <key>CFBundleExecutable</key><string>seyir</string>
        \\  <key>CFBundleIconFile</key><string>seyir</string>
        \\  <key>CFBundlePackageType</key><string>APPL</string>
        \\  <key>CFBundleShortVersionString</key><string>{s}</string>
        \\  <key>CFBundleVersion</key><string>{s}</string>
        \\  <key>LSMinimumSystemVersion</key><string>{d}.{d}</string>
        \\  <key>LSUIElement</key><true/>
        \\  <key>NSHighResolutionCapable</key><true/>
        \\  <key>NSLocalNetworkUsageDescription</key><string>Phones on the network play seyir.</string>
        \\</dict>
        \\</plist>
        \\
    , .{ version, version, mac_min.major, mac_min.minor }));
    const parts = [_]*std.Build.Step{
        &b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = contents ++ "/MacOS" } } }).step,
        &b.addInstallFile(plist, contents ++ "/Info.plist").step,
        &b.addInstallFile(b.path("zig/app/seyir.icns"), contents ++ "/Resources/seyir.icns").step,
    };
    const codesign = b.addSystemCommand(&.{ "codesign", "--force", "--sign", sign });
    codesign.addDirectoryArg(.{ .relative = .{ .base = .install_prefix, .sub_path = "seyir.app" } });
    codesign.has_side_effects = true;
    for (parts) |p| codesign.step.dependOn(p);
    step.dependOn(&codesign.step);
}

/// The tools' weights zig build bundle builds in, named as the tools look
/// for them.
const bundled_files = [_][]const u8{
    "scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt",
    "beat_this-final0.ckpt",
    "maest-519l/model.safetensors",
    "maest-519l/config.json",
    "effnet/discogs-effnet-bsdynamic-1.onnx",
    "effnet/discogs_label_embeddings-effnet-bs64-1.onnx",
} ++ effnet_heads ++ allin1_folds;

/// As zig/stems/allin1.zig names them.
const allin1_folds = [_][]const u8{
    "allin1/harmonix-fold0-0vra4ys2.pth", "allin1/harmonix-fold1-3ozjhtsj.pth",
    "allin1/harmonix-fold2-gmgo0nsy.pth", "allin1/harmonix-fold3-i92b7m8p.pth",
    "allin1/harmonix-fold4-1bql5qo0.pth", "allin1/harmonix-fold5-x4z5zeef.pth",
    "allin1/harmonix-fold6-x7t226rq.pth", "allin1/harmonix-fold7-qwwskhg6.pth",
    "allin1/raveform-fold3-mrkbf2f8.pth", "allin1/all-fold0-40pa2vpn.pth",
};

const effnet_heads = blk: {
    const heads = [_][]const u8{ "voice_instrumental", "timbre", "danceability", "mood_happy", "mood_sad", "mood_aggressive", "mood_relaxed", "mood_party" };
    var out: [2 * heads.len][]const u8 = undefined;
    for (heads, 0..) |h, i| {
        out[2 * i] = "effnet/" ++ h ++ "-discogs-effnet-1.onnx";
        out[2 * i + 1] = "effnet/" ++ h ++ "-discogs-effnet-1.json";
    }
    break :blk out;
};

/// The host's page, served from its binary, and MIDI for the controllers.
fn addHost(b: *std.Build, mod: *std.Build.Module) void {
    const web = b.addOptions();
    web.addOption([]const []const u8, "files", &web_files);
    mod.addOptions("web", web);
    const dist = webDist(b);
    for (web_built) |f| mod.addAnonymousImport(b.fmt("web/{s}", .{f}), .{ .root_source_file = dist.path(b, f) });
    embedDir(b, mod, "controllers");
    embedDir(b, mod, "transitions");
    addBearssl(b, mod);
    if (mod.resolved_target.?.result.os.tag == .macos) {
        mod.linkFramework("CoreMIDI", .{});
        mod.linkFramework("CoreFoundation", .{});
    }
    if (mod.resolved_target.?.result.os.tag == .windows) mod.linkSystemLibrary("winmm", .{});
}

/// BearSSL for HTTPS (zig/tls.zig): all of its src, and the shim over it.
fn addBearssl(b: *std.Build, mod: *std.Build.Module) void {
    const dep = b.dependency("bearssl", .{});
    const io = b.graph.io;
    var files: std.ArrayList([]const u8) = .empty;
    var src = dep.builder.root.openDir(io, "src", .{ .iterate = true }) catch |e| std.debug.panic("bearssl/src: {t}", .{e});
    defer src.close(io);
    var walker = src.walk(b.allocator) catch @panic("OOM");
    defer walker.deinit();
    while (walker.next(io) catch |e| std.debug.panic("bearssl/src: {t}", .{e})) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.path, ".c")) files.append(b.allocator, b.dupe(e.path)) catch @panic("OOM");
    }
    mod.link_libc = true;
    mod.addIncludePath(dep.path("inc"));
    mod.addIncludePath(dep.path("src"));
    mod.addCSourceFiles(.{ .root = dep.path("src"), .files = files.items, .flags = &.{ "-std=gnu99", "-w" } });
    mod.addCSourceFile(.{ .file = b.path("zig/tls.c"), .flags = &.{"-std=c99"} });
}

/// Every .json in `sub` built in: `@import(sub).files` names them, and
/// `@embedFile(sub ++ "/" ++ name)` reads one. Contributors add a file; no list to edit.
fn embedDir(b: *std.Build, mod: *std.Build.Module, comptime sub: []const u8) void {
    const io = b.graph.io;
    var names: std.ArrayList([]const u8) = .empty;
    b.dependOnDirectoryMetadata(b.path(sub));
    if (b.root.openDir(io, sub, .{ .iterate = true })) |d| {
        var dir = d;
        defer dir.close(io);
        var it = dir.iterate();
        while (it.next(io) catch |e| std.debug.panic("{s}: {t}", .{ sub, e })) |e| {
            if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".json")) continue;
            const name = b.dupe(e.name);
            names.append(b.allocator, name) catch @panic("OOM");
            mod.addAnonymousImport(b.fmt(sub ++ "/{s}", .{name}), .{ .root_source_file = b.path(b.fmt(sub ++ "/{s}", .{name})) });
        }
    } else |_| {}
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    const o = b.addOptions();
    o.addOption([]const []const u8, "files", names.items);
    mod.addOptions(sub, o);
}

/// `av`: FFmpeg's libraries built in (av.c), not ffmpeg on PATH.
fn addConfig(b: *std.Build, mod: *std.Build.Module, av: bool) void {
    const o = b.addOptions();
    o.addOption(bool, "av", av);
    mod.addOptions("config", o);
}

/// Served by the host, embedded in its binary: the page as Vite builds it.
const web_built = [_][]const u8{ "index.html", "app.js", "app.css", "sw.js", "manifest.webmanifest", "icon.svg", "favicon.svg" };
const web_files = web_built;

var web_dist: ?std.Build.LazyPath = null;

/// web/ (Svelte + TypeScript) built by Vite, once per build and again only when its sources change.
fn webDist(b: *std.Build) std.Build.LazyPath {
    if (web_dist) |d| return d;
    const vite = b.addSystemCommand(&.{ "npm", "exec", "--", "vite", "build", "--emptyOutDir", "--outDir" });
    const out = vite.addOutputDirectoryArg("web");
    vite.setCwd(b.path("web"));
    vite.removeEnvironmentVariable("FORCE_COLOR");
    vite.expectExitCode(0);
    for ([_][]const u8{ "index.html", "package.json", "package-lock.json", "vite.config.ts", "svelte.config.js", "tsconfig.json" }) |f|
        vite.addFileInput(b.path(b.fmt("web/{s}", .{f})));
    const io = b.graph.io;
    for ([_][]const u8{ "web/src", "web/public" }) |sub| {
        var dir = b.root.openDir(io, sub, .{ .iterate = true }) catch |e| std.debug.panic("{s}: {t}", .{ sub, e });
        defer dir.close(io);
        var walker = dir.walk(b.allocator) catch @panic("OOM");
        defer walker.deinit();
        // The configure phase is cached: a file added or removed must rerun it.
        b.dependOnDirectoryMetadata(b.path(sub));
        while (walker.next(io) catch |e| std.debug.panic("{s}: {t}", .{ sub, e })) |e| switch (e.kind) {
            .file => vite.addFileInput(b.path(b.fmt("{s}/{s}", .{ sub, e.path }))),
            .directory => b.dependOnDirectoryMetadata(b.path(b.fmt("{s}/{s}", .{ sub, e.path }))),
            else => {},
        };
    }
    web_dist = out;
    return out;
}

/// An executable's module, ReleaseFast like the engine it links, with the
/// audio output.
fn appModule(b: *std.Build, root: []const u8, target: std.Build.ResolvedTarget, seyir: *std.Build.Module) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path(root),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "seyir", .module = seyir }},
        .link_libc = true,
    });
    mod.addIncludePath(b.dependency("miniaudio", .{}).path(""));
    mod.addCSourceFile(.{ .file = b.path("zig/ma_out.c"), .flags = &ma_flags });
    return mod;
}

fn addPffft(b: *std.Build, mod: *std.Build.Module) void {
    const dep = b.dependency("pffft", .{});
    mod.link_libc = true;
    mod.addIncludePath(dep.path("include/pffft"));
    mod.addCSourceFiles(.{
        .root = dep.path("src"),
        .files = &.{ "pffft.c", "pffft_common.c" },
        .flags = &.{ "-D_USE_MATH_DEFINES", "-DPFFFT_STATIC_DEFINE" },
    });
}

fn addSoxr(b: *std.Build, mod: *std.Build.Module) void {
    const dep = b.dependency("soxr", .{});
    mod.link_libc = true;
    mod.addIncludePath(b.path("zig/soxr"));
    mod.addIncludePath(dep.path("src"));
    mod.addCSourceFiles(.{
        .root = dep.path("src"),
        .files = &.{ "soxr.c", "data-io.c", "dbesi0.c", "filter.c", "fft4g64.c", "cr.c", "cr32.c", "fft4g32.c", "cr64.c" },
        .flags = &.{ "-std=gnu89", "-DSOXR_LIB", "-w" },
    });
    mod.addCSourceFile(.{ .file = b.path("zig/soxr/soxr_hq.c") });
}

const ma_flags = [_][]const u8{ "-DMA_NO_ENCODING", "-DMA_NO_GENERATION", "-DMA_NO_RESOURCE_MANAGER", "-DMA_NO_NODE_GRAPH", "-DMA_NO_ENGINE" };

fn addMiniaudio(b: *std.Build, mod: *std.Build.Module) void {
    mod.link_libc = true;
    mod.addIncludePath(b.dependency("miniaudio", .{}).path(""));
    mod.addCSourceFiles(.{ .root = b.path("zig"), .files = &.{ "miniaudio.c", "ma_decode.c" }, .flags = &ma_flags });
    if (mod.resolved_target.?.result.os.tag == .macos) {
        mod.addCSourceFile(.{ .file = b.path("zig/at_length.c") });
        mod.linkFramework("AudioToolbox", .{});
        mod.linkFramework("CoreAudio", .{});
        mod.linkFramework("CoreFoundation", .{});
    }
    if (mod.resolved_target.?.result.os.tag == .linux) {
        // miniaudio loads libasound with dlopen: no ALSA headers or library needed to build.
        for ([_][]const u8{ "dl", "pthread", "m" }) |lib| mod.linkSystemLibrary(lib, .{});
    }
}
