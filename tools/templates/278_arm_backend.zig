//
// ─── Exercise 278: a backend for the machine you built ────────────────
//
// 195 rendered kernels as C and let a C compiler do the rest. tinygrad
// does that on CPUs too (its clang backend), but for some devices it
// writes the machine code itself: the AMD backend assembles RDNA
// instructions, the NV backend writes the GPU's own commands. Here there
// is a choice to make. Our processor has a C compiler (224-232), so we
// could render 195's C and hand it over. We don't, for two reasons:
//
//   - that compiler is a stack machine (227): every value goes to memory
//     and back, and every float op would still need lowering to 276's
//     fixed point, which it knows nothing about;
//   - the interesting part of a backend is exactly what the C route
//     hides: which instruction for which UOp, and which register for
//     which value.
//
// So this backend reads 199's flat list of UOps and writes assembly for
// 216's assembler. Three passes, the way real register allocators are
// built (this one is Poletto and Sarkar's "linear scan", 1999, the one
// JITs use because it is fast):
//
// 1. LIVE INTERVALS. A value is live from the line that makes it to the
//    last line that reads it. One catch, and it's the whole difficulty of
//    allocating registers in loops: a value made BEFORE a loop and read
//    INSIDE it is read again on every trip round, so it must live until
//    the loop's END, even if its last reader sits earlier in the list.
//    199 hoists x[i] and i*n out of inner loops: that's these values.
//
//        0  v = i * 4                     v: from 0
//        1  RANGE k                          (loop opens)
//        2  ... reads v ...               last reader: 2
//        3  ... does other work ...
//        4  END k                         but v must live to 4
//
// 2. LINEAR SCAN. Walk the intervals by start. Free the registers of
//    intervals that ended BEFORE this one starts (an operand that ends
//    exactly here still holds a register, so a result never lands on its
//    own operand). Take a free register if there is one. If not, someone
//    goes to memory, a stack slot, for their whole life: whichever of
//    this value and the live ones ENDS LAST, since it would hold a
//    register longest. A spilled value is loaded into a scratch register
//    (r1-r3) each time it's read, and stored after it's made.
//
// 3. INSTRUCTION SELECTION, one UOp at a time, with the hardware's gaps
//    filled from 276 and 277:
//
//    INDEX(p, i) + LOAD     ldr rd, [rp, ri, lsl #2]: the address mode
//                           does the "* 4" and the add for free
//    ADD                    add (Q16.16 adds as an int)
//    MUL                    mul for ints; bl __fixmul for floats (276)
//    MAX, CMPLT, WHERE      cmp, then conditional moves: no branches
//    DIV, MOD               277's plans, picked with 185's bounds
//    RANGE ... END          mov ri, #0  /  add, cmp, blt
//    a size-1 ALLOC         a register: the accumulator (tinygrad's DEFINE_REG)
//
//    Small constants become immediates (`add r4, r4, #1`), others come
//    from the literal pool. A kernel is a function that takes 195's
//    `void **b` in r0, and keeps r4-r11 for its values: the calling
//    convention (227) says those survive a call to __fixmul.
//
// The test that matters most: a matmul compiled with 8 registers, with 3,
// with none at all, must give the same answer to the last bit, because
// spilling changes where values live and never what they are.
//
// YOUR TASK: the loop rule in liveIntervals, the expiry and the spill
// choice in linearScan, and the address mode and the loop's branch in
// the code generator.
//
const std = @import("std");

//@export arm_backend
/// 199's explicitLoads: an INDEX read as a value gets a LOAD.
fn withLoads(g: *ml.Graph, ast: *const ml.UOp) !*const ml.UOp {
    var done = ml.Subst.init(g.alloc);
    for (ml.toposort(g, ast, false)) |u| {
        const src = try g.alloc.alloc(*const ml.UOp, u.src.len);
        for (u.src, src, 0..) |s, *n, i| {
            n.* = done.get(s) orelse s;
            const is_target = (u.op == .store and i == 0) or u.op == .index or u.op == .load;
            if (s.op == .index and !is_target) n.* = try g.load(n.*);
        }
        try done.put(u, try g.new(u.op, src, u.arg));
    }
    return done.get(ast).?;
}

/// A kernel body (a CALL's src[0]) as 199's flat list.
fn linearKernel(g: *ml.Graph, body: *const ml.UOp) ![]const *const ml.UOp {
    var edges = std.AutoHashMap(*const ml.UOp, *const ml.UOp).init(g.alloc);
    return ml.linearize(g, try withLoads(g, try ml.lowerReduces(g, body, &edges)), &edges);
}

/// Does this UOp make a value that needs a register (or a stack slot)?
/// Constants are written where they're used; INDEX becomes part of an
/// address; AFTER is the same memory as its src[0].
fn holdsValue(u: *const ml.UOp) bool {
    return switch (u.op) {
        .param, .alloc, .range, .load, .add, .mul, .max, .cmplt, .cmpne, .where, .xor, .shl, .div, .mod => true,
        else => false,
    };
}

/// What a value is when it's read: through AFTER to the memory itself.
fn underlying(u: *const ml.UOp) *const ml.UOp {
    var x = u;
    while (x.op == .after) x = x.src[0];
    return x;
}

const Interval = struct { start: usize, end: usize };
const Intervals = std.AutoArrayHashMapUnmanaged(*const ml.UOp, Interval);

/// The values `u` reads when it runs: its srcs, looking through INDEX (an
/// address is read where it's used) and AFTER (only its memory is read;
/// its other srcs are ordering).
fn readsOf(u: *const ml.UOp, out: *std.ArrayList(*const ml.UOp), alloc: std.mem.Allocator) !void {
    const srcs = if (u.op == .after) u.src[0..1] else u.src;
    for (srcs) |s| {
        if (s.op == .index or s.op == .after) try readsOf(s, out, alloc) else if (holdsValue(s)) try out.append(alloc, s);
    }
}

/// Each value's interval of positions in `list`, in order of start.
fn liveIntervals(alloc: std.mem.Allocator, list: []const *const ml.UOp) !Intervals {
    var iv: Intervals = .empty;
    for (list, 0..) |u, i| {
        if (holdsValue(u)) try iv.put(alloc, u, .{ .start = i, .end = i });
    }
    for (list, 0..) |u, i| {
        if (u.op == .index or u.op == .after) continue; // read by whoever uses them
        var reads: std.ArrayList(*const ml.UOp) = .empty;
        try readsOf(u, &reads, alloc);
        for (reads.items) |s| {
            const e = iv.getPtr(s).?;
            e.end = @max(e.end, i);
        }
    }
    // A value made before a loop and read inside it lives to the loop's END.
    for (list, 0..) |u, close| {
        if (u.op != .end) continue;
        for (u.src[1..]) |rng| {
            const open = std.mem.indexOfScalar(*const ml.UOp, list, rng).?;
            for (iv.values()) |*e| {
                if (⟪e.start < open and e.end > open and e.end < close|||???⟫) e.end = close;
            }
        }
    }
    return iv;
}

/// Where a value lives: a register, or a word of the stack frame.
const Loc = union(enum) { reg: u4, slot: u32 };

const Allocation = struct {
    locs: std.AutoHashMap(*const ml.UOp, Loc),
    slots: u32,
    /// The registers used: the kernel saves these and restores them.
    used: [16]bool,
};

/// Poletto and Sarkar's linear scan, over the registers in `regs`.
fn linearScan(alloc: std.mem.Allocator, iv: *const Intervals, regs: []const u4) !Allocation {
    var out: Allocation = .{ .locs = .init(alloc), .slots = 0, .used = @splat(false) };
    var free: std.ArrayList(u4) = .empty;
    try free.appendSlice(alloc, regs);
    std.mem.reverse(u4, free.items); // pop() hands them out in order
    var active: std.ArrayList(*const ml.UOp) = .empty; // values holding a register
    for (iv.keys(), iv.values()) |u, me| {
        // free the registers of values that ended before this one starts
        var k: usize = 0;
        while (k < active.items.len) {
            const other = active.items[k];
            if (⟪iv.get(other).?.end < me.start|||???⟫) {
                try free.append(alloc, out.locs.get(other).?.reg);
                _ = active.swapRemove(k);
            } else k += 1;
        }
        if (free.pop()) |r| {
            try out.locs.put(u, .{ .reg = r });
            out.used[r] = true;
            try active.append(alloc, u);
            continue;
        }
        // No register: whichever ends last goes to memory.
        var last: ?usize = null;
        for (active.items, 0..) |other, j| {
            if (last == null or iv.get(other).?.end > iv.get(active.items[last.?]).?.end) last = j;
        }
        if (last != null and ⟪iv.get(active.items[last.?]).?.end > me.end|||???⟫) {
            const victim = active.items[last.?];
            try out.locs.put(u, out.locs.get(victim).?); // take its register
            try out.locs.put(victim, .{ .slot = out.slots });
            active.items[last.?] = u;
        } else {
            try out.locs.put(u, .{ .slot = out.slots });
        }
        out.slots += 1;
    }
    return out;
}

/// r4 to r11: what a function may keep across calls (227).
const all_regs = [_]u4{ 4, 5, 6, 7, 8, 9, 10, 11 };

/// A constant as the 32-bit word the machine works with. In a float
/// context it is Q16.16 (276), and the infinities that identities use
/// (max starts at -inf) become the ends of the range.
fn constWord(c: *const ml.UOp, float: bool) !i32 {
    const v = ml.constValue(c);
    if (!float or c.dtype == .bool) return @intCast(@as(i64, @intFromFloat(v)));
    if (std.math.isInf(v)) return if (v > 0) std.math.maxInt(i32) else std.math.minInt(i32);
    return toFix(v);
}

const KernelGen = struct {
    w: *std.Io.Writer,
    name: []const u8,
    a: Allocation,
    pos: std.AutoHashMap(*const ml.UOp, usize),
    /// How many instructions of each kind the kernel's text has: for 279.
    fixmul_calls: usize = 0,
    div_calls: usize = 0,

    fn line(k: *KernelGen, comptime fmt: []const u8, args: anytype) !void {
        try k.w.writeAll("        ");
        try k.w.print(fmt, args);
        try k.w.writeAll("\n");
    }

    fn reg(r: u4) []const u8 {
        return ([_][]const u8{ "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr", "pc" })[r];
    }

    /// Puts a word into register `scratch`.
    fn constant(k: *KernelGen, scratch: []const u8, word: i32) !void {
        const u: u32 = @bitCast(word);
        if (arm.encodeImm(u) != null) return k.line("mov   {s}, #{d}", .{ scratch, u });
        if (arm.encodeImm(~u) != null) return k.line("mvn   {s}, #{d}", .{ scratch, ~u });
        try k.line("ldr   {s}, ={d}", .{ scratch, u });
    }

    /// The register that holds `u` now: its own, or `scratch` after a
    /// load from its slot (or after making the constant).
    fn read(k: *KernelGen, u: *const ml.UOp, scratch: []const u8, float: bool) ![]const u8 {
        const x = underlying(u);
        if (x.op == .constant) {
            try k.constant(scratch, try constWord(x, float));
            return scratch;
        }
        switch (k.a.locs.get(x) orelse return error.Unsupported) {
            .reg => |r| return reg(r),
            .slot => |s| {
                try k.line("ldr   {s}, [sp, #{d}]", .{ scratch, 4 * s });
                return scratch;
            },
        }
    }

    /// A second operand: `#n` if it's a constant an instruction can hold.
    fn operand2(k: *KernelGen, u: *const ml.UOp, scratch: []const u8, float: bool) ![]const u8 {
        if (u.op == .constant) {
            const word: u32 = @bitCast(try constWord(u, float));
            if (arm.encodeImm(word) != null) return std.fmt.allocPrint(k.a.locs.allocator, "#{d}", .{word});
        }
        return k.read(u, scratch, float);
    }

    /// Where to compute `u`: its register, or r0 to be stored after.
    fn target(k: *KernelGen, u: *const ml.UOp) []const u8 {
        return switch (k.a.locs.get(u).?) {
            .reg => |r| reg(r),
            .slot => "r0",
        };
    }

    /// After computing `u` into target(u): to its slot, if it has one.
    fn done(k: *KernelGen, u: *const ml.UOp) !void {
        switch (k.a.locs.get(u).?) {
            .reg => {},
            .slot => |s| try k.line("str   r0, [sp, #{d}]", .{4 * s}),
        }
    }

    /// Copies register `from` into `u`'s place.
    fn moveTo(k: *KernelGen, u: *const ml.UOp, from: []const u8) !void {
        switch (k.a.locs.get(u).?) {
            .reg => |r| if (!std.mem.eql(u8, reg(r), from)) try k.line("mov   {s}, {s}", .{ reg(r), from }),
            .slot => |s| try k.line("str   {s}, [sp, #{d}]", .{ from, 4 * s }),
        }
    }

    /// The address of memory `m` (an INDEX, or a buffer itself) as
    /// [base, ...], with the base in r2 and the index in r3 if needed.
    fn address(k: *KernelGen, m: *const ml.UOp) ![]const u8 {
        const alloc = k.a.locs.allocator;
        if (m.op != .index) return std.fmt.allocPrint(alloc, "[{s}]", .{try k.read(m, "r2", false)});
        if (m.src.len != 2) return error.Unsupported;
        const base = try k.read(m.src[0], "r2", false);
        const i = m.src[1];
        if (i.op == .constant and ml.constValue(i) >= 0 and ml.constValue(i) < 1024) {
            return std.fmt.allocPrint(alloc, "[{s}, #{d}]", .{ base, 4 * @as(u32, @intFromFloat(ml.constValue(i))) });
        }
        const idx = try k.read(i, "r3", false);
        return std.fmt.allocPrint(alloc, ⟪"[{s}, {s}, lsl #2]"|||???⟫, .{ base, idx });
    }

    fn isAccumulator(m: *const ml.UOp) bool {
        return underlying(m).op == .alloc;
    }

    fn uop(k: *KernelGen, u: *const ml.UOp) !void {
        const float = u.dtype.isFloat();
        switch (u.op) {
            .constant, .index, .after, .stack, .sink => {},
            .param => {
                // r3 still holds the kernel's argument array: params come first (199)
                try k.line("ldr   {s}, [r3, #{d}]", .{ k.target(u), 4 * u.arg.param.slot });
                try k.done(u);
            },
            .alloc => if (ml.prod(u.shape) > 1) return error.Unsupported, // a register, from linearScan
            .range => {
                try k.constant(k.target(u), 0);
                try k.done(u);
                try k.w.print(".L{s}_{d}:\n", .{ k.name, k.pos.get(u).? });
            },
            .end => {
                // close the loops, the last one opened first: by position,
                // since END's srcs needn't be in the order they opened
                const rngs = try k.a.locs.allocator.dupe(*const ml.UOp, u.src[1..]);
                std.mem.sort(*const ml.UOp, rngs, &k.pos, struct {
                    fn later(pos: *const std.AutoHashMap(*const ml.UOp, usize), a: *const ml.UOp, b: *const ml.UOp) bool {
                        return pos.get(a).? > pos.get(b).?;
                    }
                }.later);
                for (rngs) |rng| {
                    if (rng.src[0].intValue() == null) return error.Unsupported; // a symbolic size (075)
                    const i = try k.read(rng, "r1", false);
                    try k.line("add   {s}, {s}, #1", .{ i, i });
                    try k.moveTo(rng, i);
                    try k.line("cmp   {s}, {s}", .{ i, try k.operand2(rng.src[0], "r2", false) });
                    try k.line(⟪"blt   .L{s}_{d}"|||???⟫, .{ k.name, k.pos.get(rng).? });
                }
            },
            .load => {
                const m = u.src[0];
                if (isAccumulator(m)) return k.moveTo(u, try k.read(m, "r1", float));
                try k.line("ldr   {s}, {s}", .{ k.target(u), try k.address(m) });
                try k.done(u);
            },
            .store => {
                const m = u.src[0];
                const value_float = if (isAccumulator(m)) underlying(m).dtype.isFloat() else m.dtype.isFloat();
                const v = try k.read(u.src[1], "r1", value_float);
                if (isAccumulator(m)) return k.moveTo(underlying(m), v);
                try k.line("str   {s}, {s}", .{ v, try k.address(m) });
            },
            .add, .xor => {
                const a = try k.read(u.src[0], "r1", float);
                const b = try k.operand2(u.src[1], "r2", float);
                const op = if (u.op == .xor) "eor" else if (u.dtype == .bool) "orr" else "add";
                try k.line("{s}   {s}, {s}, {s}", .{ op, k.target(u), a, b });
                try k.done(u);
            },
            .mul => {
                const a = try k.read(u.src[0], "r1", float);
                const b = try k.read(u.src[1], "r2", float);
                if (float) {
                    try k.line("mov   r0, {s}", .{a});
                    try k.line("mov   r1, {s}", .{b});
                    try k.line("bl    __fixmul", .{});
                    k.fixmul_calls += 1;
                    try k.moveTo(u, "r0");
                } else {
                    try k.line("{s}   {s}, {s}, {s}", .{ if (u.dtype == .bool) "and" else "mul", k.target(u), a, b });
                    try k.done(u);
                }
            },
            .shl => {
                const a = try k.read(u.src[0], "r1", false);
                const b = try k.operand2(u.src[1], "r2", false);
                try k.line("mov   {s}, {s}, lsl {s}", .{ k.target(u), a, b });
                try k.done(u);
            },
            .max => {
                const a = try k.read(u.src[0], "r1", float);
                const b = try k.operand2(u.src[1], "r2", float);
                try k.line("cmp   {s}, {s}", .{ a, b });
                try k.line("mov   {s}, {s}", .{ k.target(u), a });
                try k.line("movlt {s}, {s}", .{ k.target(u), b });
                try k.done(u);
            },
            .cmplt, .cmpne => {
                const f = u.src[0].dtype.isFloat() or u.src[1].dtype.isFloat();
                const a = try k.read(u.src[0], "r1", f);
                const b = try k.operand2(u.src[1], "r2", f);
                try k.line("cmp   {s}, {s}", .{ a, b });
                try k.line("mov   {s}, #0", .{k.target(u)});
                try k.line("mov{s} {s}, #1", .{ if (u.op == .cmplt) "lt" else "ne", k.target(u) });
                try k.done(u);
            },
            .where => {
                const c = try k.read(u.src[0], "r1", false);
                const yes = try k.read(u.src[1], "r2", float);
                const no = try k.read(u.src[2], "r3", float);
                try k.line("cmp   {s}, #0", .{c});
                try k.line("mov   {s}, {s}", .{ k.target(u), no });
                try k.line("movne {s}, {s}", .{ k.target(u), yes });
                try k.done(u);
            },
            .div, .mod => {
                if (float) return error.Unsupported;
                const x = try k.read(u.src[0], "r1", false);
                const b = ml.bounds(u.src[0]);
                const d = u.src[1].intValue();
                const plan = divPlan(d, b[0], b[1]);
                if (plan == .call) {
                    try k.line("mov   r0, {s}", .{x});
                    try k.line("mov   r1, {s}", .{try k.read(u.src[1], "r2", false)});
                    try k.line("bl    __floordiv", .{});
                    k.div_calls += 1;
                    return k.moveTo(u, if (u.op == .div) "r0" else "r1");
                }
                try emitDivMod(k.w, plan, if (u.op == .div) .div else .mod, d.?, k.target(u), x);
                try k.done(u);
            },
            else => return error.Unsupported,
        }
    }
};

const BackendOptions = struct {
    /// The registers values may live in: a subset of r4-r11.
    regs: []const u4 = &all_regs,
};

const KernelStats = struct { fixmul_calls: usize, div_calls: usize, slots: u32 };

/// One kernel body as an assembly function called `name`.
fn emitKernel(g: *ml.Graph, body: *const ml.UOp, name: []const u8, w: *std.Io.Writer, opts: BackendOptions) !KernelStats {
    const list = try linearKernel(g, body);
    const iv = try liveIntervals(g.alloc, list);
    var k: KernelGen = .{ .w = w, .name = name, .a = try linearScan(g.alloc, &iv, opts.regs), .pos = .init(g.alloc) };
    for (list, 0..) |u, i| try k.pos.put(u, i);
    // the prologue: save lr and the registers we use, make room for the slots
    try w.print("{s}:\n", .{name});
    try k.line("str   lr, [sp, #-4]!", .{});
    for (all_regs) |r| if (k.a.used[r]) try k.line("str   {s}, [sp, #-4]!", .{KernelGen.reg(r)});
    if (k.a.slots > 0) {
        try k.constant("r12", @intCast(4 * k.a.slots));
        try k.line("sub   sp, sp, r12", .{});
    }
    try k.line("mov   r3, r0", .{}); // the argument array, for the params
    var params_done = false;
    for (list) |u| {
        if (u.op == .param and params_done) return error.Unsupported;
        if (u.op != .param and u.op != .constant and u.op != .stack and u.op != .alloc) params_done = true;
        k.uop(u) catch |err| {
            if (err == error.Unsupported) std.debug.print("the ARM backend can't compile {s} ({s})\n", .{ @tagName(u.op), @tagName(u.dtype) });
            return err;
        };
    }
    if (k.a.slots > 0) {
        try k.constant("r12", @intCast(4 * k.a.slots));
        try k.line("add   sp, sp, r12", .{});
    }
    var r: usize = all_regs.len;
    while (r > 0) {
        r -= 1;
        if (k.a.used[all_regs[r]]) try k.line("ldr   {s}, [sp], #4", .{KernelGen.reg(all_regs[r])});
    }
    try k.line("ldr   pc, [sp], #4", .{});
    try k.line(".ltorg", .{});
    return .{ .fixmul_calls = k.fixmul_calls, .div_calls = k.div_calls, .slots = k.a.slots };
}

/// A buffer's starting contents: reals (for f32, stored as Q16.16) or ints.
const Feed = struct { buf: *const ml.UOp, values: []const f64 };

/// A whole program: a start-up that calls each kernel in turn with its
/// buffers, the kernels, the runtime (276's __fixmul, 277's __floordiv
/// and libc's division), and the buffers. Every buffer gets a label.
const ArmProgram = struct {
    source: []const u8,
    labels: std.AutoHashMap(*const ml.UOp, []const u8),
    stats: []const KernelStats,

    fn label(p: *const ArmProgram, buf: *const ml.UOp) []const u8 {
        return p.labels.get(underlying(buf)).?;
    }
};

fn compileForArm(g: *ml.Graph, calls: []const *const ml.UOp, feeds: []const Feed, opts: BackendOptions) !ArmProgram {
    const alloc = g.alloc;
    var labels = std.AutoHashMap(*const ml.UOp, []const u8).init(alloc);
    var bufs: std.ArrayList(*const ml.UOp) = .empty;
    for (calls) |c| for (c.src[1..]) |a| {
        const b = underlying(a);
        if (labels.contains(b)) continue;
        try labels.put(b, try std.fmt.allocPrint(alloc, "buf{d}", .{bufs.items.len}));
        try bufs.append(alloc, b);
    };
    var out: std.Io.Writer.Allocating = .init(alloc);
    const w = &out.writer;
    try w.writeAll("_start: mov   sp, #0x10000\n");
    for (calls, 0..) |_, i| try w.print("        ldr   r0, =.Largs{d}\n        bl    kernel{d}\n", .{ i, i });
    try w.writeAll("        swi   0\n        .ltorg\n");
    for (calls, 0..) |c, i| {
        try w.print(".Largs{d}:\n", .{i});
        for (c.src[1..]) |a| try w.print("        .word {s}\n", .{labels.get(underlying(a)).?});
    }
    const stats = try alloc.alloc(KernelStats, calls.len);
    for (calls, stats, 0..) |c, *st, i| st.* = try emitKernel(g, c.src[0], try std.fmt.allocPrint(alloc, "kernel{d}", .{i}), w, opts);
    try w.writeAll(fixmul_asm);
    try w.writeAll(floordiv_asm);
    try w.writeAll(try libcDivision(alloc));
    try w.writeAll("        .ltorg\n");
    for (bufs.items) |b| {
        const n = @max(ml.prod(b.shape), 1);
        try w.print("{s}:\n", .{labels.get(b).?});
        const feed = for (feeds) |f| {
            if (underlying(f.buf) == b) break f.values;
        } else null;
        if (feed) |vals| {
            if (vals.len != n) return error.WrongFeedSize;
            for (vals) |v| {
                const word: i32 = if (b.dtype.isFloat()) try toFix(v) else @intFromFloat(v);
                try w.print("        .word 0x{x}\n", .{@as(u32, @bitCast(word))});
            }
        } else try w.print("        .space {d}\n", .{4 * n});
    }
    return .{ .source = out.written(), .labels = labels, .stats = stats };
}

/// A buffer's contents after a run, as reals.
fn readBuffer(alloc: std.mem.Allocator, ran: *const Ran, p: *const ArmProgram, buf: *const ml.UOp) ![]f64 {
    const b = underlying(buf);
    const n = @max(ml.prod(b.shape), 1);
    const words = try alloc.alloc(i32, n);
    ran.words(p.label(b), n, words);
    const out = try alloc.alloc(f64, n);
    for (out, words) |*o, v| o.* = if (b.dtype.isFloat()) fromFix(v) else @floatFromInt(v);
    return out;
}
//@end

const testing = std.testing;

//@export arm_backend_test
/// The interpreter's answer (188), the reference for everything here.
fn reference(g: *ml.Graph, out: *const ml.UOp, feeds: []const Feed) ![]const f64 {
    var it = ml.Interp.init(g);
    for (feeds) |f| @memcpy(it.storage(f.buf), f.values);
    return (try it.eval(out)).data;
}

/// Schedules `out`, runs it on the emulator, and returns what it computed.
fn runOnArm(g: *ml.Graph, out: *const ml.UOp, feeds: []const Feed, opts: BackendOptions) !struct { got: []f64, ran: Ran, prog: ArmProgram } {
    const s = try ml.schedule(g, &.{out});
    const prog = try compileForArm(g, s.calls, feeds, opts);
    const ran = try runMetered(g.alloc, prog.source, 20_000_000);
    return .{ .got = try readBuffer(g.alloc, &ran, &prog, s.lower.filled.get(out).?.src[0]), .ran = ran, .prog = prog };
}

fn randomReals(alloc: std.mem.Allocator, rand: std.Random, n: usize, scale: f64) ![]f64 {
    const v = try alloc.alloc(f64, n);
    for (v) |*x| x.* = @round((rand.float(f64) - 0.5) * 2 * scale * 1000) / 1000;
    return v;
}

fn gemm(g: *ml.Graph, a_buf: *const ml.UOp, b_buf: *const ml.UOp, m: usize, k: usize, n: usize) !*const ml.UOp {
    // 195's matmul, for any shapes: C[i, j] = sum over k of A[i, k] * B[k, j]
    const a = try g.reshape(a_buf, &.{ m, k });
    const b = try g.reshape(b_buf, &.{ k, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{m}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}
//@end

/// Checks the property the intervals exist for, on a kernel's list: a
/// value read inside a loop it was made outside of lives to the loop's END.
fn checkLoopRule(list: []const *const ml.UOp, iv: *const Intervals) !void {
    for (list, 0..) |u, close| {
        if (u.op != .end) continue;
        for (u.src[1..]) |rng| {
            const open = std.mem.indexOfScalar(*const ml.UOp, list, rng).?;
            for (iv.keys(), iv.values()) |v, e| {
                if (e.start >= open) continue;
                for (list[open + 1 .. close]) |user| {
                    var reads: std.ArrayList(*const ml.UOp) = .empty;
                    try readsOf(user, &reads, testing.allocator);
                    defer reads.deinit(testing.allocator);
                    if (std.mem.indexOfScalar(*const ml.UOp, reads.items, v) != null) try testing.expect(e.end >= close);
                }
            }
        }
    }
}

test "live intervals: values from outside a loop live to its END" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    const c = try gemm(&g, g.buffer(0, .f32, 12), g.buffer(1, .f32, 20), 3, 4, 5);
    const s = try ml.schedule(&g, &.{c});
    const list = try linearKernel(&g, s.calls[0].src[0]);
    const iv = try liveIntervals(g.alloc, list);
    try checkLoopRule(list, &iv);
    // every range lives exactly from its RANGE to its END
    var loops: usize = 0;
    for (list, 0..) |u, i| {
        if (u.op != .end) continue;
        for (u.src[1..]) |rng| {
            try testing.expectEqual(i, iv.get(rng).?.end);
            loops += 1;
        }
    }
    try testing.expectEqual(3, loops);
    // the params are made first and read in the innermost loop: they live to the outer END
    var last_end: usize = 0;
    for (list, 0..) |u, i| if (u.op == .end) {
        last_end = i;
    };
    for (list) |u| if (u.op == .param) try testing.expectEqual(last_end, iv.get(u).?.end);
}

test "linear scan: no two live values share a register" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    const c = try gemm(&g, g.buffer(0, .f32, 12), g.buffer(1, .f32, 20), 3, 4, 5);
    const s = try ml.schedule(&g, &.{c});
    const list = try linearKernel(&g, s.calls[0].src[0]);
    const iv = try liveIntervals(g.alloc, list);
    for (0..all_regs.len + 1) |n| {
        const a = try linearScan(g.alloc, &iv, all_regs[0..n]);
        var in_regs: usize = 0;
        for (iv.keys(), iv.values()) |u, e| {
            const loc = a.locs.get(u).?;
            if (loc == .slot) continue;
            in_regs += 1;
            try testing.expect(std.mem.indexOfScalar(u4, all_regs[0..n], loc.reg) != null);
            for (iv.keys(), iv.values()) |v, f| {
                if (u == v) continue;
                const overlap = e.start <= f.end and f.start <= e.end;
                if (overlap and a.locs.get(v).? == .reg) try testing.expect(a.locs.get(v).?.reg != loc.reg);
            }
        }
        // every value has a home, and the slots are numbered without gaps
        try testing.expectEqual(iv.count(), in_regs + a.slots);
        if (n == 0) try testing.expectEqual(@as(usize, 0), in_regs);
        // the most values live at once, or all the registers, are in use at the busiest point
        var busiest: usize = 0;
        for (0..list.len) |p| {
            var live: usize = 0;
            for (iv.values()) |e| live += @intFromBool(e.start <= p and p <= e.end);
            busiest = @max(busiest, live);
        }
        if (busiest <= n) try testing.expectEqual(@as(u32, 0), a.slots);
    }
}

test "the spill choice: the value that ends last goes to memory" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    // three made-up intervals, two registers: the longest one is spilled,
    // even though it came first
    const a = g.int(1);
    const b = g.int(2);
    const c = g.int(3);
    var iv: Intervals = .empty;
    try iv.put(g.alloc, a, .{ .start = 0, .end = 10 });
    try iv.put(g.alloc, b, .{ .start = 1, .end = 3 });
    try iv.put(g.alloc, c, .{ .start = 2, .end = 4 });
    const al = try linearScan(g.alloc, &iv, &.{ 4, 5 });
    try testing.expect(al.locs.get(a).? == .slot);
    try testing.expect(al.locs.get(b).? == .reg and al.locs.get(c).? == .reg);
    try testing.expectEqual(Loc{ .reg = 4 }, al.locs.get(c).?); // a's register, handed on
    // and when the newcomer ends last, it is the one that waits in memory
    var iv2: Intervals = .empty;
    try iv2.put(g.alloc, a, .{ .start = 0, .end = 3 });
    try iv2.put(g.alloc, b, .{ .start = 1, .end = 4 });
    try iv2.put(g.alloc, c, .{ .start = 2, .end = 10 });
    const al2 = try linearScan(g.alloc, &iv2, &.{ 4, 5 });
    try testing.expect(al2.locs.get(c).? == .slot);
    try testing.expectEqual(@as(u32, 1), al2.slots);
    // a register comes free the line after its value's last reader, not on it
    var iv3: Intervals = .empty;
    try iv3.put(g.alloc, a, .{ .start = 0, .end = 2 });
    try iv3.put(g.alloc, b, .{ .start = 2, .end = 5 });
    const al3 = try linearScan(g.alloc, &iv3, &.{4});
    try testing.expect(al3.locs.get(a).? == .reg and al3.locs.get(b).? == .slot);
    var iv4: Intervals = .empty;
    try iv4.put(g.alloc, a, .{ .start = 0, .end = 1 });
    try iv4.put(g.alloc, b, .{ .start = 2, .end = 5 });
    const al4 = try linearScan(g.alloc, &iv4, &.{4});
    try testing.expectEqual(Loc{ .reg = 4 }, al4.locs.get(b).?);
}

test "an elementwise kernel on your emulator: relu(x * w + 1)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(278);
    const n = 40;
    const x = g.buffer(0, .f32, n);
    const w = g.buffer(1, .f32, n);
    const y = try g.alu(.max, &.{ try g.add(try g.mul(x, w), try g.expand(g.float(1), &.{n})), try g.expand(g.float(0), &.{n}) });
    const feeds = [_]Feed{ .{ .buf = x, .values = try randomReals(g.alloc, prng.random(), n, 4) }, .{ .buf = w, .values = try randomReals(g.alloc, prng.random(), n, 4) } };
    const want = try reference(&g, y, &feeds);
    const r = try runOnArm(&g, y, &feeds, .{});
    var zeros: usize = 0;
    for (want, r.got) |a, b| {
        try testing.expectApproxEqAbs(a, b, 8.0 / 65536.0); // 276's bound, with |x|, |w| <= 4
        zeros += @intFromBool(a == 0);
    }
    try testing.expect(zeros > 5 and zeros < n - 5); // the relu did cut some
    try testing.expectEqual(@as(usize, 1), r.prog.stats[0].fixmul_calls);
    try testing.expectEqual(@as(u32, 0), r.prog.stats[0].slots); // eight registers are plenty
}

test "reductions: an int max with negative numbers, and a float sum" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(2780);
    const rand = prng.random();
    // max over each column of a (6, 5) i32 matrix: exact
    const xi = g.buffer(0, .i32, 30);
    const mx = try g.reduce(try g.reshape(xi, &.{ 6, 5 }), .max, 1);
    const ints = try g.alloc.alloc(f64, 30);
    for (ints) |*v| v.* = @floatFromInt(rand.intRangeAtMost(i32, -100000, -1)); // all negative: the identity must be -2^31
    const feeds_i = [_]Feed{.{ .buf = xi, .values = ints }};
    try testing.expectEqualSlices(f64, try reference(&g, mx, &feeds_i), (try runOnArm(&g, mx, &feeds_i, .{})).got);
    // sum over each row of a (4, 9) f32 matrix
    const xf = g.buffer(1, .f32, 36);
    const sm = try g.reduce(try g.permute(try g.reshape(xf, &.{ 4, 9 }), &.{ 1, 0 }), .add, 1);
    const feeds_f = [_]Feed{.{ .buf = xf, .values = try randomReals(g.alloc, rand, 36, 100) }};
    const want = try reference(&g, sm, &feeds_f);
    const got = (try runOnArm(&g, sm, &feeds_f, .{})).got;
    // the inputs were already multiples of 0.001, rounded once each: 9 of them
    for (want, got) |a, b| try testing.expectApproxEqAbs(a, b, 9 * 0.5 / 65536.0);
}

test "index maths: DIV and MOD from a reshape, and a DIV that needs libc" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(27800);
    const rand = prng.random();
    // 195's example: a permute then a reshape makes DIV and MOD by 3
    const x = g.buffer(0, .i32, 12);
    const p = try g.reshape(try g.permute(try g.reshape(x, &.{ 3, 4 }), &.{ 1, 0 }), &.{ 2, 6 });
    const q = try g.reduce(try g.permute(p, &.{ 1, 0 }), .add, 1);
    const vals = try g.alloc.alloc(f64, 12);
    for (vals, 0..) |*v, i| v.* = @floatFromInt(@as(i32, 1) << @intCast(i)); // every element shows in the sums
    const feeds = [_]Feed{.{ .buf = x, .values = vals }};
    const r = try runOnArm(&g, q, &feeds, .{});
    try testing.expectEqualSlices(f64, try reference(&g, q, &feeds), r.got);
    // the bounds were known, so: no division at all, only multiplies
    try testing.expectEqual(@as(usize, 0), r.prog.stats[0].div_calls);
    try testing.expect(std.mem.indexOf(u8, r.prog.source, "bl    __floordiv") == null);
    // a tensor DIV: the dividend comes from memory, so nothing is known
    // about it, and the plan is a call. Floor, for negatives too.
    const y = g.buffer(1, .i32, 16);
    const yd = try g.alu(.div, &.{ y, try g.expand(g.int(7), &.{16}) });
    const ym = try g.alu(.mod, &.{ y, try g.expand(g.int(-3), &.{16}) });
    const yv = try g.alloc.alloc(f64, 16);
    for (yv) |*v| v.* = @floatFromInt(rand.intRangeAtMost(i32, -1000, 1000));
    const feeds_y = [_]Feed{.{ .buf = y, .values = yv }};
    const rd = try runOnArm(&g, yd, &feeds_y, .{});
    try testing.expectEqualSlices(f64, try reference(&g, yd, &feeds_y), rd.got);
    try testing.expectEqual(@as(usize, 1), rd.prog.stats[0].div_calls);
    try testing.expectEqualSlices(f64, try reference(&g, ym, &feeds_y), (try runOnArm(&g, ym, &feeds_y, .{})).got);
}

test "one layer of a network: relu(x @ w + b), two loops closed by one END" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(2780000);
    const rand = prng.random();
    const x = g.buffer(0, .f32, 6 * 4);
    const w = g.buffer(1, .f32, 4 * 8);
    const b = g.buffer(2, .f32, 8);
    const h0 = try g.add(try gemm(&g, x, w, 6, 4, 8), try g.expand(b, &.{6}));
    const h = try g.alu(.max, &.{ h0, try g.expand(g.float(0), &.{ 6, 8 }) });
    const feeds = [_]Feed{
        .{ .buf = x, .values = try randomReals(g.alloc, rand, 24, 1) },
        .{ .buf = w, .values = try randomReals(g.alloc, rand, 32, 1) },
        .{ .buf = b, .values = try randomReals(g.alloc, rand, 8, 0.5) },
    };
    const want = try reference(&g, h, &feeds);
    const r = try runOnArm(&g, h, &feeds, .{});
    // four products of numbers up to 1 (276: 2^-15 each) and a rounded bias
    for (want, r.got) |a, v| try testing.expectApproxEqAbs(a, v, 4 * 2.0 / 65536.0 + 0.5 / 65536.0);
    // the case this test is for: one END closing two loops, its ranges
    // listed in another order than they opened
    const s = try ml.schedule(&g, &.{h});
    const list = try linearKernel(&g, s.calls[0].src[0]);
    var two_at_once = false;
    for (list) |u| {
        if (u.op == .end and u.src.len > 2) two_at_once = true;
    }
    try testing.expect(two_at_once);
}

test "a matmul with 8 registers, with 3, with none: the same bits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(278000);
    const a = g.buffer(0, .f32, 12);
    const b = g.buffer(1, .f32, 20);
    const c = try gemm(&g, a, b, 3, 4, 5);
    const feeds = [_]Feed{ .{ .buf = a, .values = try randomReals(g.alloc, prng.random(), 12, 3) }, .{ .buf = b, .values = try randomReals(g.alloc, prng.random(), 20, 3) } };
    const want = try reference(&g, c, &feeds);
    var first: ?[]f64 = null;
    var cycles: [all_regs.len + 1]u64 = undefined;
    for (0..all_regs.len + 1) |n| {
        const r = try runOnArm(&g, c, &feeds, .{ .regs = all_regs[0..n] });
        // four products of numbers up to 3: well inside 276's bound
        for (want, r.got) |w, v| try testing.expectApproxEqAbs(w, v, 4 * (6.0 / 131072.0 + 1.0 / 65536.0) + 1e-9);
        if (first) |f| try testing.expectEqualSlices(f64, f, r.got) else first = r.got;
        cycles[n] = r.ran.meter.cycles;
        if (n == 0) try testing.expect(r.prog.stats[0].slots > 0);
    }
    try testing.expect(cycles[all_regs.len] < cycles[0]);
    std.debug.print("\n(3,4) @ (4,5) matmul, cycles by number of registers:", .{});
    for (cycles, 0..) |cy, n| std.debug.print(" {d}:{d}", .{ n, cy });
    std.debug.print("\n", .{});
}

test "what the backend can't do, it says" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, 4);
    const y = try g.alu(.recip, &.{x}); // a float divide: a project of its own
    const s = try ml.schedule(&g, &.{y});
    try testing.expectError(error.Unsupported, compileForArm(&g, s.calls, &.{}, .{}));
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above. Part V is in the namespace
// `ml` and Part VII in `arm`: both have an `Op`.

//@include fixed_point
//@include divide

const ml = struct {
    //@include dtypes
    //@include uop_core
    //@include uop_rules
    //@include alu
    //@include substitute
    //@include bounds
    //@include uir_parse
    //@include uir_print
    //@include interp
    //@include interp_movement
    //@include symbolic
    //@include movement_ranges
    //@include rangeify_walk
    //@include rangeify_lower
    //@include kernels
    //@include render_c
    //@include linearize_uops
};

const arm = struct {
    //@include c_lex
    //@include c_expr
    //@include c_parse
    //@include c_gen
    //@include c_lower
    //@include linker
    //@include libc
    //@include verilog_sim
    //@include arm_enc
    //@include arm_alu
    //@include arm_asm_line
    //@include arm_asm
    //@include arm_emu
    //@include v_datapath
    //@include v_cpu
    //@include v_cpu_mem
    //@include cosim
};
