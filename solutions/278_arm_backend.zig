// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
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
                if (e.start < open and e.end > open and e.end < close) e.end = close;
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
            if (iv.get(other).?.end < me.start) {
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
        if (last != null and iv.get(active.items[last.?]).?.end > me.end) {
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
        return std.fmt.allocPrint(alloc, "[{s}, {s}, lsl #2]", .{ base, idx });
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
                    try k.line("blt   .L{s}_{d}", .{ k.name, k.pos.get(rng).? });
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

const testing = std.testing;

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

/// Q16.16: a real number as an i32 with 16 bits of fraction.
const frac_bits = 16;
const fix_one = 1 << frac_bits; // 1.0, as Q16.16

/// x as Q16.16, rounded to the nearest. error.OutOfRange if it doesn't fit.
fn toFix(x: f64) error{OutOfRange}!i32 {
    const scaled = @round(x * 65536.0);
    if (!(scaled >= -2147483648.0 and scaled <= 2147483647.0)) return error.OutOfRange;
    return @intFromFloat(scaled);
}

fn fromFix(v: i32) f64 {
    return @as(f64, @floatFromInt(v)) / fix_one;
}

/// What __fixmul must compute: the low 32 bits of floor(a * b / 2^16).
fn fixmulRef(a: i32, b: i32) i32 {
    return @truncate((@as(i64, a) * b) >> frac_bits);
}

/// The split: al = a - (ah << 16), the low half (0..65535), into r0,
/// with ah in r2. One instruction.
const fixmul_split_a =
    \\        sub   r0, r0, r2, lsl #16
    \\
;

/// al*bl is in r12: keep only its top 16 bits. It is unsigned.
const fixmul_low =
    \\        mov   r12, r12, lsr #16
    \\
;

/// The last line: r0 = r12 + (ah*bh << 16), with ah*bh in r0.
const fixmul_high =
    \\        add   r0, r12, r0, lsl #16
    \\
;

/// r0 = r0 * r1 in Q16.16. Changes r1 to r3 and r12 (230's calling
/// convention lets a function do that), and nothing else.
const fixmul_asm =
    \\__fixmul:
    \\        mov   r2, r0, asr #16        @ ah: the high half, signed
    \\
++ fixmul_split_a ++
    \\        mov   r3, r1, asr #16        @ bh
    \\        sub   r1, r1, r3, lsl #16    @ bl
    \\        mul   r12, r0, r1            @ al*bl
    \\
++ fixmul_low ++
    \\        mul   r0, r3, r0             @ al*bh (al is used up)
    \\        add   r12, r12, r0
    \\        mul   r0, r2, r1             @ ah*bl
    \\        add   r12, r12, r0
    \\        mul   r0, r2, r3             @ ah*bh
    \\
++ fixmul_high ++
    \\        mov   pc, lr
    \\
;

/// Cycles on 221's Verilog CPU, counted on 218's emulator.
const Meter = struct {
    cycles: u64 = 0,
    instructions: u64 = 0,
    loads: u64 = 0,

    fn step(m: *Meter, cpu: *arm.Cpu, mem: anytype) arm.Event {
        const insn = mem.read(cpu.r[arm.PC], 4) catch 0;
        const runs = if (std.enums.fromInt(arm.Cond, insn >> 28)) |c| arm.condPasses(c, cpu.flags) else false;
        const is_load = insn >> 26 & 0b11 == 0b01 and insn >> 20 & 1 == 1;
        const event = cpu.step(mem);
        switch (event) {
            .ok => {
                m.instructions += 1;
                m.cycles += 2; // FETCH and EXEC, whether it ran or not
                if (runs and is_load) {
                    m.loads += 1;
                    m.cycles += 1; // the LOAD state
                }
            },
            .swi => m.cycles += 2, // the halt: the Verilog counts its FETCH and EXEC too
            else => {},
        }
        return event;
    }

    fn run(m: *Meter, cpu: *arm.Cpu, mem: anytype, limit: usize) ?arm.Event {
        for (0..limit) |_| {
            const event = m.step(cpu, mem);
            if (event != .ok) return event;
        }
        return null;
    }
};

/// A program that ran on the emulator: its RAM, labels and cost.
const Ran = struct {
    board: arm.Board,
    syms: std.StringHashMapUnmanaged(u32),
    meter: Meter,
    cpu: arm.Cpu,

    /// The i32 words at a label.
    fn words(r: *const Ran, label: []const u8, n: usize, out: []i32) void {
        const at = r.syms.get(label).?;
        for (out[0..n], 0..) |*w, i| w.* = @bitCast(std.mem.readInt(u32, r.board.ram[at + 4 * i ..][0..4], .little));
    }
};

/// Assembles `source` at address 0 and runs it to its swi, from 64 KB of
/// RAM with the stack at the top: the same machine as the Verilog's.
fn runMetered(alloc: std.mem.Allocator, source: []const u8, limit: usize) !Ran {
    var line: usize = 0;
    const prog = arm.assemble(alloc, source, 0, &line) catch |err| {
        var lines = std.mem.splitScalar(u8, source, '\n');
        var n: usize = 1;
        while (lines.next()) |text| : (n += 1) {
            if (n == line) std.debug.print("the assembler says {s} about line {d}:\n{s}\n", .{ @errorName(err), n, text });
        }
        return err;
    };
    var ran: Ran = .{ .board = try arm.Board.init(alloc, 0x10000), .syms = prog.syms.map, .meter = .{}, .cpu = .{} };
    ran.board.load(0, prog.code);
    const event = ran.meter.run(&ran.cpu, &ran.board, limit) orelse return error.RanTooLong;
    if (event != .swi) {
        std.debug.print("stopped at pc 0x{x}: {any}\n", .{ ran.cpu.r[arm.PC], event });
        return error.ProgramCrashed;
    }
    return ran;
}
const DivPlan = union(enum) {
    /// d = 2^k: asr and a mask, for any sign
    shift: u5,
    /// x in 0..hi: q = (x * m) >> s
    magic: struct { m: u32, s: u5 },
    /// __floordiv, on top of libc's __divsi3
    call,
};

const DivOp = enum { div, mod };

/// How to divide by `d` (null: not a constant) a dividend that is known
/// to be in lo..hi (185's bounds, which can be infinite).
fn divPlan(d: ?i64, lo: f64, hi: f64) DivPlan {
    const c = d orelse return .call;
    if (c > 0 and c & (c - 1) == 0) return .{ .shift = @intCast(std.math.log2_int(u64, @intCast(c))) };
    if (c <= 0 or lo < 0 or !(hi < 2147483648.0)) return .call;
    const top: u64 = @intFromFloat(hi);
    const dd: u64 = @intCast(c);
    for (0..32) |s| {
        const two_s = @as(u64, 1) << @intCast(s);
        const m = (two_s + dd - 1) / dd; // ceil(2^s / d)
        const e = m * dd - two_s;
        if (top * e < two_s and top * m < (1 << 32)) return .{ .magic = .{ .m = @intCast(m), .s = @intCast(s) } };
    }
    return .call;
}

/// Writes the instructions for rd = rx DIV d or rx MOD d, for a shift or
/// magic plan. rd and rx must be different registers; r12 is scratch.
fn emitDivMod(w: *std.Io.Writer, plan: DivPlan, op: DivOp, d: i64, rd: []const u8, rx: []const u8) !void {
    switch (plan) {
        .shift => |k| switch (op) {
            .div => if (k == 0) try w.print("        mov   {s}, {s}\n", .{ rd, rx }) else try w.print("        mov   {s}, {s}, asr #{d}\n", .{ rd, rx, k }),
            .mod => if (k == 0)
                try w.print("        mov   {s}, #0\n", .{rd})
            else if (arm.encodeImm((@as(u32, 1) << k) - 1) != null)
                try w.print("        and   {s}, {s}, #{d}\n", .{ rd, rx, (@as(u32, 1) << k) - 1 })
            else // too wide for one constant: shift the high bits out, and back
                try w.print("        mov   {s}, {s}, lsl #{d}\n        mov   {s}, {s}, lsr #{d}\n", .{ rd, rx, 32 - @as(u6, k), rd, rd, 32 - @as(u6, k) }),
        },
        .magic => |mg| {
            try w.print("        ldr   r12, ={d}\n        mul   {s}, {s}, r12\n", .{ mg.m, rd, rx });
            if (mg.s != 0) try w.print("        mov   {s}, {s}, {s} #{d}\n", .{ rd, rd, "lsr", mg.s });
            if (op == .mod) {
                // x - q * d
                try w.print("        ldr   r12, ={d}\n        mul   r12, {s}, r12\n        sub   {s}, {s}, r12\n", .{ d, rd, rd, rx });
            }
        },
        .call => return error.NeedsCall,
    }
}

/// __floordiv: r0 = r0 DIV r1, r1 = r0 MOD r1, rounded down (183).
/// Changes r2, r3 and r12, like any function. Needs libc's __divsi3.
const floordiv_head =
    \\__floordiv:
    \\        str   lr, [sp, #-4]!
    \\        str   r0, [sp, #-4]!         @ x
    \\        str   r1, [sp, #-4]!         @ d
    \\        bl    __divsi3               @ r0 = q, rounded toward zero
    \\        ldr   r3, [sp], #4           @ d
    \\        ldr   r2, [sp], #4           @ x
    \\        mul   r1, r0, r3
    \\        sub   r1, r2, r1             @ r = x - q * d: C's remainder, with x's sign
    \\        cmp   r1, #0
    \\        beq   .Lfloordiv_done        @ exact: nothing to fix
    \\
;

/// The fix-up. r0 = q, r1 = r (not 0), r3 = d. `teq` sets N to the sign
/// of r XOR d: N is set when their signs differ. Then (two instructions,
/// both conditional on mi) q goes down by one and r goes up by d.
const floordiv_fix =
    \\        teq   r1, r3
    \\        submi r0, r0, #1
    \\        addmi r1, r1, r3
    \\
;

const floordiv_asm = floordiv_head ++ floordiv_fix ++
    \\.Lfloordiv_done:
    \\        ldr   pc, [sp], #4
    \\
;

/// libc's division (230), compiled by your C compiler (224-228), as
/// assembly to put in a program.
fn libcDivision(alloc: std.mem.Allocator) ![]u8 {
    var line: u32 = 0;
    return arm.cCompile(alloc, arm.libc_division, &line);
}

const ml = struct {
    const DType = enum {
        void,
        bool,
        weakint,
        i32,
        weakfloat,
        f32,

        fn isInt(d: DType) bool {
            return d == .weakint or d == .i32;
        }
        fn isFloat(d: DType) bool {
            return d == .weakfloat or d == .f32;
        }
    };

    /// A literal as written in a program: a bool, an integer or a float.
    const Literal = union(enum) { boolean: bool, int: i64, float: f64 };

    /// The dtype of a bare literal. tinygrad: the CONST case of dtype_from_uop.
    fn literalDType(lit: Literal) DType {
        return switch (lit) {
            .boolean => .bool,
            .int => .weakint,
            .float => .weakfloat,
        };
    }

    /// Where a type sits on the chain bool -> weakint -> i32 -> weakfloat -> f32.
    fn rank(d: DType) u8 {
        return switch (d) {
            .void => unreachable, // void has no value, so it never meets anything
            .bool => 0,
            .weakint => 1,
            .i32 => 2,
            .weakfloat => 3,
            .f32 => 4,
        };
    }

    /// The least upper bound: the dtype of a + b. tinygrad: least_upper_dtype.
    fn lub(a: DType, b: DType) DType {
        return if (rank(a) >= rank(b)) a else b;
    }

    /// The dtype a value gets when it has to be stored. tinygrad: strong_dtype.
    fn commit(d: DType) DType {
        return switch (d) {
            .weakint => .i32,
            .weakfloat => .f32,
            else => d,
        };
    }

    /// Float-only ops (RECIP, EXP2, ...) need a float. tinygrad: least_upper_float.
    fn leastUpperFloat(d: DType) DType {
        if (d == .weakint) return .weakfloat;
        if (d.isFloat()) return d;
        return lub(d, .f32);
    }
    const Op = enum {
        constant, // a literal; its value is the arg
        param, //    an input of a CALL. arg: slot and dtype. src[0]: its shape
        call, //     src[0] is the body, src[1..] are the arguments
        buffer, //   memory that outlives everything. arg: slot and dtype. src[0]: its shape
        @"extern", // memory handed in from outside, like a C pointer argument. arg as BUFFER's
        alloc, //    memory that lives inside one call, like C's `float a[10]`
        range, //    a loop counter 0, 1, ..., src[0] - 1. arg: its slot (its name)
        end, //      closes the ranges src[1..] around src[0]
        after, //    src[0], once src[1..] have happened
        stack, //    a new leading axis, made of the srcs
        index, //    pops leading axes off src[0], one per index src
        load,
        store, //    writes src[1] into src[0]
        cast,
        bitcast, //  the same 32 bits, read as another dtype: f32 <-> i32
        recip,
        add,
        mul,
        max,
        xor,
        shl,
        div, //      floor division, like Python's //
        mod, //      floor modulo, like Python's %
        cmplt,
        cmpne,
        where,
        reshape,
        expand,
        permute,
        pad,
        shrink,
        reduce, //   arg: the op (add, mul or max) and how many leading axes to pop
        stage, //    materializes src[0] over the ranges src[1..]
        sink, //     groups its srcs: the root of a graph, or of a kernel
        assert, //   tests only: src[0] must equal src[1]

        fn isAlu(op: Op) bool {
            return switch (op) {
                .cast, .bitcast, .recip, .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .where => true,
                else => false,
            };
        }
        /// Memory that a program reads and writes, but doesn't make itself.
        fn isStorage(op: Op) bool {
            return op == .buffer or op == .@"extern";
        }
        fn isMovement(op: Op) bool {
            return switch (op) {
                .reshape, .expand, .permute, .pad, .shrink => true,
                else => false,
            };
        }
    };

    /// Where a PARAM or a buffer lives: GLOBAL memory, or the ALU, as a plain
    /// value (a scalar argument). 10-411 names these in week 2; tinygrad's
    /// AddrSpace also has LOCAL and REG. tinygrad's default is GLOBAL.
    const AddrSpace = enum { GLOBAL, ALU };
    const Param = struct { slot: u32, dtype: DType, space: AddrSpace = .GLOBAL };
    const Reduce = struct { op: Op, pop: u32 };

    const Arg = union(enum) {
        none,
        int: i64, //       a weakint CONST, or a RANGE's slot
        float: f64, //     a weakfloat CONST
        boolean: bool, //  a bool CONST
        dtype: DType, //   a CAST's target
        param: Param, //   PARAM, BUFFER, ALLOC
        reduce: Reduce, // REDUCE
    };

    const UOp = struct {
        op: Op,
        src: []const *const UOp,
        arg: Arg,
        dtype: DType,
        shape: []const usize,

        /// A CONST's value as an int (a RANGE's end, a shape argument, ...).
        fn intValue(u: *const UOp) ?i64 {
            if (u.op != .constant) return null;
            return switch (u.arg) {
                .int => |v| v,
                else => null,
            };
        }
    };

    const Error = error{Spec};

    /// What makes two UOps "the same": op, srcs (as pointers) and arg.
    const Key = struct { op: Op, src: []const *const UOp, arg: Arg };

    fn argBits(a: Arg) u64 {
        return switch (a) {
            .none => 0,
            .int => |v| @bitCast(v),
            .float => |v| @bitCast(v), // by bits: -0.0 and 0.0 are different literals
            .boolean => |v| @intFromBool(v),
            .dtype => |d| @intFromEnum(d),
            .param => |p| @as(u64, p.slot) << 9 | @as(u64, @intFromEnum(p.space)) << 8 | @intFromEnum(p.dtype),
            .reduce => |r| @as(u64, r.pop) << 8 | @intFromEnum(r.op),
        };
    }

    const KeyContext = struct {
        pub fn hash(_: KeyContext, k: Key) u64 {
            var h = std.hash.Wyhash.init(0);
            h.update(std.mem.asBytes(&k.op));
            h.update(std.mem.sliceAsBytes(k.src));
            h.update(std.mem.asBytes(&@intFromEnum(std.meta.activeTag(k.arg))));
            h.update(std.mem.asBytes(&argBits(k.arg)));
            return h.final();
        }
        pub fn eql(_: KeyContext, a: Key, b: Key) bool {
            return a.op == b.op and std.mem.eql(*const UOp, a.src, b.src) and
                std.meta.activeTag(a.arg) == std.meta.activeTag(b.arg) and argBits(a.arg) == argBits(b.arg);
        }
    };

    const Graph = struct {
        alloc: std.mem.Allocator, // an arena: UOps live as long as their graph
        cache: std.HashMap(Key, *const UOp, KeyContext, 80),
        why: []const u8 = "", //    why the last UOp couldn't be made

        fn init(alloc: std.mem.Allocator) Graph {
            return .{ .alloc = alloc, .cache = .init(alloc) };
        }

        /// The one way to make a UOp: hash-consed, with dtype and shape worked out.
        fn new(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error!*const UOp {
            if (g.cache.get(.{ .op = op, .src = src, .arg = arg })) |u| return u;
            try g.checkSrcs(op, src);
            const dtype = try dtypeOf(g, op, src, arg);
            const shape = try shapeOf(g, op, src, arg);
            const u = g.alloc.create(UOp) catch @panic("out of memory");
            u.* = .{ .op = op, .src = g.alloc.dupe(*const UOp, src) catch @panic("out of memory"), .arg = arg, .dtype = dtype, .shape = shape };
            g.cache.put(.{ .op = op, .src = u.src, .arg = arg }, u) catch @panic("out of memory");
            return u;
        }

        /// The right number of srcs, and no void where a value is needed.
        fn checkSrcs(g: *Graph, op: Op, src: []const *const UOp) Error!void {
            const ok = switch (op) {
                .constant => src.len == 0,
                .param, .buffer, .@"extern", .alloc, .range, .cast, .bitcast, .recip, .load => src.len == 1,
                .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .store, .assert, .reshape, .expand, .permute => src.len == 2,
                .where, .pad, .shrink => src.len == 3,
                .index, .after, .end, .stage, .call, .reduce => src.len >= 1,
                .stack, .sink => true,
            };
            if (!ok) return g.fail("wrong number of srcs for this op");
            if (op == .range and (src[0].intValue() orelse -1) < 0) return g.fail("a RANGE's end must be an int literal");
            if (op.isAlu() or (op == .stack and src.len > 0)) {
                for (src) |s| if (s.dtype == .void) return g.fail("a void value can't be used here");
            }
        }

        fn fail(g: *Graph, why: []const u8) Error {
            g.why = why;
            return error.Spec;
        }

        fn cat(g: *Graph, a: []const usize, b: []const usize) []const usize {
            return std.mem.concat(g.alloc, usize, &.{ a, b }) catch @panic("out of memory");
        }

        // ── literals ──
        fn int(g: *Graph, v: i64) *const UOp {
            return g.new(.constant, &.{}, .{ .int = v }) catch unreachable;
        }
        fn float(g: *Graph, v: f64) *const UOp {
            return g.new(.constant, &.{}, .{ .float = v }) catch unreachable;
        }
        fn boolean(g: *Graph, v: bool) *const UOp {
            return g.new(.constant, &.{}, .{ .boolean = v }) catch unreachable;
        }
        /// A list of ints the way tinygrad writes a shape: one int is a CONST,
        /// anything else a STACK of them. (tinygrad: shape_to_shape_arg)
        fn ints(g: *Graph, vs: []const usize) *const UOp {
            if (vs.len == 1) return g.int(@intCast(vs[0]));
            const c = g.alloc.alloc(*const UOp, vs.len) catch @panic("out of memory");
            for (vs, c) |v, *u| u.* = g.int(@intCast(v));
            return g.new(.stack, c, .none) catch unreachable;
        }
        /// Read a shape argument back.
        fn asInts(g: *Graph, u: *const UOp) Error![]const usize {
            if (u.intValue()) |v| {
                const out = g.alloc.alloc(usize, 1) catch @panic("out of memory");
                out[0] = std.math.cast(usize, v) orelse return g.fail("shape arguments can't be negative");
                return out;
            }
            if (u.op != .stack) return g.fail("a shape argument must be a CONST or a STACK of CONSTs");
            const out = g.alloc.alloc(usize, u.src.len) catch @panic("out of memory");
            for (u.src, out) |s, *o| {
                const v = s.intValue() orelse return g.fail("a shape argument must be a CONST or a STACK of CONSTs");
                o.* = std.math.cast(usize, v) orelse return g.fail("shape arguments can't be negative");
            }
            return out;
        }

        // ── memory and loops ──
        fn buffer(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
            const shape: []const usize = if (size) |n| &.{n} else &.{};
            return g.new(.buffer, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
        }
        fn externBuf(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
            const shape: []const usize = if (size) |n| &.{n} else &.{};
            return g.new(.@"extern", &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
        }
        fn param(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
            const shape: []const usize = if (size) |n| &.{n} else &.{};
            return g.new(.param, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
        }
        fn local(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
            const shape: []const usize = if (size) |n| &.{n} else &.{};
            return g.new(.alloc, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
        }
        fn range(g: *Graph, n: usize, slot: i64) *const UOp {
            return g.new(.range, &.{g.int(@intCast(n))}, .{ .int = slot }) catch unreachable;
        }
        fn index(g: *Graph, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
            return g.new(.index, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, idx }) catch @panic("out of memory"), .none);
        }
        fn load(g: *Graph, x: *const UOp) Error!*const UOp {
            return g.new(.load, &.{x}, .none);
        }
        fn store(g: *Graph, target: *const UOp, value: *const UOp) Error!*const UOp {
            return g.new(.store, &.{ target, value }, .none);
        }
        fn after(g: *Graph, x: *const UOp, deps: []const *const UOp) Error!*const UOp {
            return g.new(.after, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, deps }) catch @panic("out of memory"), .none);
        }
        fn end(g: *Graph, x: *const UOp, ranges: []const *const UOp) Error!*const UOp {
            return g.new(.end, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, ranges }) catch @panic("out of memory"), .none);
        }
        fn stage(g: *Graph, x: *const UOp, ranges: []const *const UOp) Error!*const UOp {
            return g.new(.stage, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, ranges }) catch @panic("out of memory"), .none);
        }
        fn call(g: *Graph, body: *const UOp, args: []const *const UOp) Error!*const UOp {
            return g.new(.call, std.mem.concat(g.alloc, *const UOp, &.{ &.{body}, args }) catch @panic("out of memory"), .none);
        }
        fn sink(g: *Graph, srcs: []const *const UOp) Error!*const UOp {
            return g.new(.sink, srcs, .none);
        }
        fn assertEq(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
            return g.new(.assert, &.{ a, b }, .none);
        }

        // ── ALU ──
        fn stack(g: *Graph, srcs: []const *const UOp) Error!*const UOp {
            return g.new(.stack, srcs, .none);
        }
        fn alu(g: *Graph, op: Op, srcs: []const *const UOp) Error!*const UOp {
            return g.new(op, srcs, .none);
        }
        fn add(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
            return g.new(.add, &.{ a, b }, .none);
        }
        fn mul(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
            return g.new(.mul, &.{ a, b }, .none);
        }
        fn cmplt(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
            return g.new(.cmplt, &.{ a, b }, .none);
        }
        fn where(g: *Graph, c: *const UOp, a: *const UOp, b: *const UOp) Error!*const UOp {
            return g.new(.where, &.{ c, a, b }, .none);
        }
        fn cast(g: *Graph, x: *const UOp, dtype: DType) Error!*const UOp {
            return g.new(.cast, &.{x}, .{ .dtype = dtype });
        }
        fn bitcast(g: *Graph, x: *const UOp, dtype: DType) Error!*const UOp {
            return g.new(.bitcast, &.{x}, .{ .dtype = dtype });
        }

        // ── movement and reduce ──
        fn reshape(g: *Graph, x: *const UOp, shape: []const usize) Error!*const UOp {
            return g.new(.reshape, &.{ x, g.ints(shape) }, .none);
        }
        fn expand(g: *Graph, x: *const UOp, front: []const usize) Error!*const UOp {
            return g.new(.expand, &.{ x, g.ints(front) }, .none);
        }
        fn permute(g: *Graph, x: *const UOp, perm: []const usize) Error!*const UOp {
            return g.new(.permute, &.{ x, g.ints(perm) }, .none);
        }
        fn pad(g: *Graph, x: *const UOp, offsets: []const usize, sizes: []const usize) Error!*const UOp {
            return g.new(.pad, &.{ x, g.ints(offsets), g.ints(sizes) }, .none);
        }
        fn shrink(g: *Graph, x: *const UOp, offsets: []const usize, sizes: []const usize) Error!*const UOp {
            return g.new(.shrink, &.{ x, g.ints(offsets), g.ints(sizes) }, .none);
        }
        fn reduce(g: *Graph, x: *const UOp, op: Op, pop: u32) Error!*const UOp {
            return g.new(.reduce, &.{x}, .{ .reduce = .{ .op = op, .pop = pop } });
        }
    };

    fn prod(s: []const usize) usize {
        var p: usize = 1;
        for (s) |v| p *= v;
        return p;
    }

    fn sameShape(a: []const usize, b: []const usize) bool {
        return std.mem.eql(usize, a, b);
    }

    /// Every UOp that root depends on, and root, with srcs before their users
    /// (023). Unless enter_calls, a CALL's body (its src[0]) isn't walked into:
    /// the PARAMs in there belong to that call, not to us. (tinygrad: toposort)
    fn toposort(g: *Graph, root: *const UOp, enter_calls: bool) []const *const UOp {
        var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
        var out: std.ArrayList(*const UOp) = .empty;
        visit(g, root, enter_calls, &seen, &out);
        return out.items;
    }

    fn visit(g: *Graph, u: *const UOp, enter_calls: bool, seen: *std.AutoHashMap(*const UOp, void), out: *std.ArrayList(*const UOp)) void {
        if (seen.contains(u)) return;
        seen.put(u, {}) catch @panic("out of memory");
        for (u.src, 0..) |s, i| {
            if (u.op == .call and i == 0 and !enter_calls) continue;
            visit(g, s, enter_calls, seen, out);
        }
        out.append(g.alloc, u) catch @panic("out of memory");
    }
    fn shapeOf(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error![]const usize {
        switch (op) {
            .constant, .range, .sink, .assert => return &.{},
            .param, .buffer, .@"extern", .alloc => {
                const s = try g.asInts(src[0]);
                if (s.len > 1) return g.fail("buffers are flat: their shape is () or (n,)");
                return s;
            },
            .stack => {
                if (src.len == 0) return &.{};
                for (src[1..]) |s| {
                    if (!sameShape(s.shape, src[0].shape)) return g.fail("a STACK's srcs must have the same shape");
                }
                return g.cat(&.{src.len}, src[0].shape);
            },
            .index => {
                const idx = src[1..];
                if (idx.len > src[0].shape.len) return g.fail("INDEX pops more axes than there are");
                var front: []const usize = &.{};
                for (idx) |i| {
                    if (!i.dtype.isInt()) return g.fail("indexes must be ints");
                    front = g.cat(front, i.shape);
                }
                return g.cat(front, src[0].shape[idx.len..]);
            },
            .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .where => {
                for (src[1..]) |s| {
                    if (!sameShape(s.shape, src[0].shape)) return g.fail("ALU srcs must have the same shape (EXPAND first)");
                }
                return src[0].shape;
            },
            .cast, .bitcast, .recip, .load, .store, .after, .end, .call => return src[0].shape,
            .reshape => {
                const s = try g.asInts(src[1]);
                if (prod(s) != prod(src[0].shape)) return g.fail("RESHAPE can't change the number of elements");
                return s;
            },
            .expand => return g.cat(try g.asInts(src[1]), src[0].shape),
            .permute => {
                const p = try g.asInts(src[1]);
                const old = src[0].shape;
                if (p.len != old.len) return g.fail("PERMUTE needs one entry per axis");
                const out = g.alloc.alloc(usize, p.len) catch @panic("out of memory");
                for (p, out, 0..) |axis, *o, i| {
                    if (axis >= old.len or std.mem.indexOfScalar(usize, p[0..i], axis) != null)
                        return g.fail("PERMUTE needs each axis exactly once");
                    o.* = old[axis];
                }
                return out;
            },
            .pad, .shrink => {
                const offsets = try g.asInts(src[1]);
                const sizes = try g.asInts(src[2]);
                const old = src[0].shape;
                if (offsets.len != old.len or sizes.len != old.len) return g.fail("PAD and SHRINK need one offset and size per axis");
                for (old, offsets, sizes) |s, off, size| {
                    // PAD puts s elements at off inside size; SHRINK takes size elements from off out of s
                    const ok = if (op == .pad) off + s <= size else off + size <= s;
                    if (!ok) return g.fail("PAD or SHRINK out of range");
                }
                return sizes;
            },
            .reduce => {
                if (arg.reduce.op != .add and arg.reduce.op != .mul and arg.reduce.op != .max) return g.fail("REDUCE's op must be add, mul or max");
                const pop = arg.reduce.pop;
                if (pop > src[0].shape.len) return g.fail("REDUCE pops more axes than there are");
                return src[0].shape[pop..];
            },
            .stage => {
                for (src[1..]) |r| if (r.op != .range) return g.fail("STAGE's axes are RANGEs");
                var front: []const usize = &.{};
                for (src[1..]) |r| front = g.cat(front, &.{@intCast(r.src[0].intValue().?)});
                return g.cat(front, src[0].shape);
            },
        }
    }

    fn dtypeOf(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error!DType {
        switch (op) {
            .constant => return switch (arg) {
                .int => .weakint,
                .float => .weakfloat,
                .boolean => .bool,
                else => unreachable,
            },
            .param, .buffer, .@"extern", .alloc => return arg.param.dtype,
            .range => return .weakint,
            .cast => return arg.dtype,
            .bitcast => {
                // 32 bits in, 32 bits out. A weak literal is committed first (181),
                // so bitcast 1.0 dtype=i32 reads the bits of the f32 1.0.
                const from = commit(src[0].dtype);
                if ((from != .i32 and from != .f32) or (arg.dtype != .i32 and arg.dtype != .f32))
                    return g.fail("BITCAST is between f32 and i32");
                return arg.dtype;
            },
            .cmplt, .cmpne => return .bool,
            .where => {
                if (src[0].dtype != .bool) return g.fail("WHERE's condition must be a bool");
                return lub(src[1].dtype, src[2].dtype);
            },
            .shl, .div, .mod => {
                if (!src[0].dtype.isInt() or !src[1].dtype.isInt()) return g.fail("SHL, DIV and MOD are for ints");
                return lub(src[0].dtype, src[1].dtype);
            },
            .xor => {
                if (src[0].dtype.isFloat() or src[1].dtype.isFloat()) return g.fail("XOR is for ints and bools");
                return lub(src[0].dtype, src[1].dtype);
            },
            .add, .mul, .max => return lub(src[0].dtype, src[1].dtype),
            .recip => return leastUpperFloat(src[0].dtype),
            .stack => {
                if (src.len == 0) return .void;
                var d = src[0].dtype;
                for (src[1..]) |x| d = lub(d, x.dtype);
                return d;
            },
            .store, .sink, .assert => return .void,
            .index, .load, .after, .end, .call, .reshape, .expand, .permute, .pad, .shrink, .reduce, .stage => return src[0].dtype,
        }
    }
    /// Python's //, and -1 for a zero divisor, as 10-411 specifies it.
    /// (tinygrad.helpers.floordiv says 0.)
    fn floorDiv(x: i64, y: i64) i64 {
        if (y == 0) return -1;
        return @divFloor(x, y);
    }

    /// Python's %, defined from floorDiv. (tinygrad.helpers.floormod)
    fn floorMod(x: i64, y: i64) i64 {
        return x - floorDiv(x, y) * y;
    }

    /// Keep the low 32 bits, read as a signed number, like ctypes.c_int32.
    fn wrapI32(x: i64) i64 {
        return @as(i32, @truncate(x));
    }

    /// Towards zero, like C. Where C gives up (NaN, or a number too big for
    /// any int: undefined behaviour), we pick an answer instead of
    /// crashing: NaN is 0, and the rest stop at the largest i64.
    fn toInt(x: f64) i64 {
        if (std.math.isNan(x)) return 0;
        const limit: f64 = @floatFromInt(std.math.maxInt(i64));
        if (x >= limit) return std.math.maxInt(i64);
        if (x <= -limit) return std.math.minInt(i64);
        return @intFromFloat(@trunc(x));
    }

    fn fromInt(x: i64) f64 {
        return @floatFromInt(x);
    }

    fn fromBool(b: bool) f64 {
        return if (b) 1 else 0;
    }

    /// Make a freshly computed value fit its dtype.
    fn fit(dtype: DType, x: f64) f64 {
        return switch (dtype) {
            .i32 => fromInt(wrapI32(toInt(x))),
            .f32 => @as(f32, @floatCast(x)),
            .bool => fromBool(x != 0),
            else => x, // weak types and void: as is
        };
    }

    /// An exact integer result as an f64. An i32 keeps its low 32 bits first:
    /// an f64 holds every integer only up to 2^53, and the product of two
    /// big i32s is up to 2^62, so converting first would lose the low bits
    /// that wrapping keeps. (267's bit-blasted multiplier caught this.)
    fn intResult(dtype: DType, v: i64) f64 {
        return fromInt(if (dtype == .i32) wrapI32(v) else v);
    }

    /// One ALU op on scalars. `dtype` is the dtype of the result (182).
    fn execAlu(op: Op, dtype: DType, s: []const f64) f64 {
        // ints (and bools) are computed exactly in i64, floats in f64
        const int_math = dtype.isInt() or dtype == .bool;
        const r: f64 = switch (op) {
            .add => if (int_math) intResult(dtype, toInt(s[0]) +% toInt(s[1])) else s[0] + s[1],
            .mul => if (int_math) intResult(dtype, toInt(s[0]) *% toInt(s[1])) else s[0] * s[1],
            .max => @max(s[0], s[1]),
            .xor => fromInt(toInt(s[0]) ^ toInt(s[1])),
            .shl => fromInt(std.math.shl(i64, toInt(s[0]), if (dtype == .i32) floorMod(toInt(s[1]), 32) else toInt(s[1]))),
            .div => fromInt(floorDiv(toInt(s[0]), toInt(s[1]))),
            .mod => fromInt(floorMod(toInt(s[0]), toInt(s[1]))),
            .cmplt => fromBool(s[0] < s[1]),
            .cmpne => fromBool(s[0] != s[1]),
            .where => if (s[0] != 0) s[1] else s[2],
            .recip => 1 / s[0], // IEEE: 1/0 is inf, 1/-0.0 is -inf
            else => unreachable,
        };
        return fit(dtype, r);
    }

    /// CAST x (of any dtype) to `to`.
    fn castValue(x: f64, to: DType) f64 {
        return switch (to) {
            .i32, .weakint => fit(to, @trunc(x)),
            else => fit(to, x),
        };
    }

    /// BITCAST x, an f32 or an i32 (a weak one is committed first, 181), to
    /// `to`: the same 32 bits, read as the other type. (182 has checked the
    /// dtypes.)
    fn bitcastValue(x: f64, from: DType, to: DType) f64 {
        const bits: u32 = if (commit(from) == .f32)
            @bitCast(@as(f32, @floatCast(x)))
        else
            @bitCast(@as(i32, @intCast(wrapI32(toInt(x)))));
        return if (to == .f32) @as(f32, @bitCast(bits)) else fromInt(@as(i32, @bitCast(bits)));
    }
    const Subst = std.AutoHashMap(*const UOp, *const UOp);

    /// `root`, with every key of `map` replaced by its value. `map` also
    /// remembers every node done so far, so shared nodes are rebuilt once.
    fn substitute(g: *Graph, root: *const UOp, map: *Subst) Error!*const UOp {
        if (map.get(root)) |done| return done;
        const src = g.alloc.alloc(*const UOp, root.src.len) catch @panic("out of memory");
        var changed = false;
        for (root.src, src, 0..) |s, *n, i| {
            if (root.op == .call and i == 0) {
                n.* = s; // a CALL's body has its own PARAMs: leave it alone
                continue;
            }
            n.* = try substitute(g, s, map);
            if (n.* != s) changed = true;
        }
        const out = if (changed) try g.new(root.op, src, root.arg) else root;
        map.put(root, out) catch @panic("out of memory");
        return out;
    }

    /// Beta reduction: the CALL's body with each PARAM replaced by its argument.
    fn inlineCall(g: *Graph, c: *const UOp) Error!*const UOp {
        std.debug.assert(c.op == .call);
        const body = c.src[0];
        const args = c.src[1..];
        var map = Subst.init(g.alloc);
        for (toposort(g, body, false)) |u| {
            if (u.op != .param) continue;
            const slot = u.arg.param.slot;
            if (slot >= args.len) return g.fail("a PARAM's slot has no argument");
            map.put(u, args[slot]) catch @panic("out of memory");
        }
        return substitute(g, body, &map);
    }
    fn constValue(u: *const UOp) f64 {
        return switch (u.arg) {
            .int => |v| @floatFromInt(v),
            .float => |v| v,
            .boolean => |v| if (v) 1 else 0,
            else => unreachable,
        };
    }

    /// The smallest and largest value u can ever have. (tinygrad: vmin, vmax)
    fn bounds(u: *const UOp) [2]f64 {
        const anything = [2]f64{ -std.math.inf(f64), std.math.inf(f64) };
        switch (u.op) {
            .constant => {
                const v = constValue(u);
                return .{ v, v };
            },
            .range => return .{ 0, @floatFromInt(u.src[0].intValue().? - 1) },
            .add => {
                const a = bounds(u.src[0]);
                const b = bounds(u.src[1]);
                return .{ a[0] + b[0], a[1] + b[1] };
            },
            .mul => {
                const a = bounds(u.src[0]);
                const b = bounds(u.src[1]);
                const p = [_]f64{ times(a[0], b[0]), times(a[0], b[1]), times(a[1], b[0]), times(a[1], b[1]) };
                return .{ @min(@min(p[0], p[1]), @min(p[2], p[3])), @max(@max(p[0], p[1]), @max(p[2], p[3])) };
            },
            .div, .mod => {
                const a = bounds(u.src[0]);
                const c = u.src[1].intValue() orelse return anything;
                if (c <= 0) return anything;
                const cf: f64 = @floatFromInt(c);
                if (u.op == .div) return .{ @floor(a[0] / cf), @floor(a[1] / cf) };
                if (a[0] >= 0 and a[1] < cf) return a;
                return .{ 0, cf - 1 };
            },
            .max => {
                const a = bounds(u.src[0]);
                const b = bounds(u.src[1]);
                return .{ @max(a[0], b[0]), @max(a[1], b[1]) };
            },
            .where => {
                const a = bounds(u.src[1]);
                const b = bounds(u.src[2]);
                return .{ @min(a[0], b[0]), @max(a[1], b[1]) };
            },
            .cmplt => {
                const a = bounds(u.src[0]);
                const b = bounds(u.src[1]);
                if (a[1] < b[0]) return .{ 1, 1 }; // always true
                if (a[0] >= b[1]) return .{ 0, 0 }; // never true
                return .{ 0, 1 };
            },
            .cast => {
                if (u.dtype == .bool) return .{ 0, 1 };
                const b = bounds(u.src[0]);
                if (!u.dtype.isInt()) return b;
                // to an int: toward zero (183), and an i32 that could wrap can be anything
                const lo = @trunc(b[0]);
                const hi = @trunc(b[1]);
                if (u.dtype == .i32 and (lo < -2147483648 or hi > 2147483647)) return .{ -2147483648, 2147483647 };
                return .{ lo, hi };
            },
            else => return if (u.dtype == .bool) .{ 0, 1 } else anything,
        }
    }

    /// The buffer an INDEX reads or writes, if it's one: BUFFER, EXTERN,
    /// PARAM or ALLOC, possibly behind AFTERs.
    fn memoryOf(u: *const UOp) ?*const UOp {
        var m = u;
        while (m.op == .after) m = m.src[0];
        return switch (m.op) {
            .buffer, .@"extern", .param, .alloc => m,
            else => null,
        };
    }

    /// 10-411's week 2 rule, checked at compile time: every INDEX into a
    /// buffer stays inside it, for every value its RANGEs can take.
    /// x * y for the corners of a range. 0 times anything is 0, even times
    /// an unknown (infinite) bound: IEEE says 0 * inf is NaN, and a NaN
    /// bound would make every comparison with it false, so an index known
    /// to be out of bounds would pass the check below.
    fn times(x: f64, y: f64) f64 {
        if (x == 0 or y == 0) return 0;
        return x * y;
    }

    fn checkIndexes(g: *Graph, root: *const UOp) Error!void {
        for (toposort(g, root, true)) |u| {
            if (u.op != .index) continue;
            const mem = memoryOf(u.src[0]) orelse continue;
            if (mem.shape.len != 1 or u.src.len != 2) return g.fail("a buffer is flat: index it with one int");
            const b = bounds(u.src[1]);
            const n: f64 = @floatFromInt(mem.shape[0]);
            if (b[0] < 0 or b[1] > n - 1) return g.fail("an INDEX can go out of bounds");
        }
    }

    /// Fold what bounds() can prove: a CMPLT that's always true or always
    /// false becomes a CONST, and a WHERE on a CONST picks its side.
    fn foldKnown(g: *Graph, root: *const UOp) Error!*const UOp {
        var done = Subst.init(g.alloc);
        for (toposort(g, root, false)) |u| {
            const src = g.alloc.alloc(*const UOp, u.src.len) catch @panic("out of memory");
            for (u.src, src) |s, *n| n.* = done.get(s) orelse s;
            var out = try g.new(u.op, src, u.arg);
            if (out.op == .cmplt) {
                const b = bounds(out);
                if (b[0] == b[1]) out = g.boolean(b[0] == 1);
            }
            if (out.op == .where and out.src[0].op == .constant) out = if (constValue(out.src[0]) == 1) out.src[1] else out.src[2];
            done.put(u, out) catch @panic("out of memory");
        }
        return done.get(root).?;
    }
    const TokenKind = enum { assign, key, ref, lparen, rparen, lbracket, rbracket, lbrace, rbrace, word };
    const Token = struct { kind: TokenKind, text: []const u8 };

    fn isWordChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_';
    }

    /// Split UIR text into tokens. Comments are dropped.
    fn tokenize(alloc: std.mem.Allocator, text: []const u8) []const Token {
        var out: std.ArrayList(Token) = .empty;
        var i: usize = 0;
        while (i < text.len) {
            const c = text[i];
            if (std.ascii.isWhitespace(c)) {
                i += 1;
                continue;
            }
            if (c == '#') {
                while (i < text.len and text[i] != '\n') i += 1;
                continue;
            }
            if (std.mem.indexOfScalar(u8, "()[]{}", c)) |k| {
                const kinds = [_]TokenKind{ .lparen, .rparen, .lbracket, .rbracket, .lbrace, .rbrace };
                out.append(alloc, .{ .kind = kinds[k], .text = text[i .. i + 1] }) catch @panic("out of memory");
                i += 1;
                continue;
            }
            var j = i + 1;
            if (c == '%') {
                while (j < text.len and isWordChar(text[j])) j += 1;
                // "%x =" defines x (spaces before the = are fine); "%x" uses it
                var k = j;
                while (k < text.len and (text[k] == ' ' or text[k] == '\t')) k += 1;
                if (k < text.len and text[k] == '=') {
                    out.append(alloc, .{ .kind = .assign, .text = text[i..j] }) catch @panic("out of memory");
                    i = k + 1;
                } else {
                    out.append(alloc, .{ .kind = .ref, .text = text[i..j] }) catch @panic("out of memory");
                    i = j;
                }
                continue;
            }
            if (isWordChar(c)) {
                while (j < text.len and isWordChar(text[j])) j += 1;
                // "slot=0" is the key "slot", then the word "0"
                if (j < text.len and text[j] == '=') {
                    out.append(alloc, .{ .kind = .key, .text = text[i..j] }) catch @panic("out of memory");
                    i = j + 1;
                    continue;
                }
            }
            // any other word: up to a space, a bracket or a comment (-inf, 1.5e+3, ...)
            while (j < text.len and !std.ascii.isWhitespace(text[j]) and std.mem.indexOfScalar(u8, "()[]{}#", text[j]) == null) j += 1;
            out.append(alloc, .{ .kind = .word, .text = text[i..j] }) catch @panic("out of memory");
            i = j;
        }
        return out.items;
    }

    /// A literal, or null if `text` isn't one. (tinygrad: _lit)
    fn literal(g: *Graph, text: []const u8) ?*const UOp {
        if (std.mem.eql(u8, text, "true")) return g.boolean(true);
        if (std.mem.eql(u8, text, "false")) return g.boolean(false);
        if (std.mem.eql(u8, text, "inf")) return g.float(std.math.inf(f64));
        if (std.mem.eql(u8, text, "-inf")) return g.float(-std.math.inf(f64));
        if (std.mem.eql(u8, text, "nan")) return g.float(std.math.nan(f64));
        if (std.mem.startsWith(u8, text, "0x")) {
            return g.int(std.fmt.parseInt(i64, text[2..], 16) catch return null);
        }
        if (std.fmt.parseInt(i64, text, 10)) |v| return g.int(v) else |_| {}
        const digits_first = text.len > 0 and (std.ascii.isDigit(text[0]) or (text[0] == '-' and text.len > 1 and std.ascii.isDigit(text[1])));
        if (!digits_first) return null;
        return g.float(std.fmt.parseFloat(f64, text) catch return null);
    }

    /// key=value args. tinygrad has more (name, device, axis, ...).
    const Args = struct { slot: ?i64 = null, dtype: ?DType = null, op: ?Op = null, pop: ?i64 = null, space: ?AddrSpace = null };

    const Names = std.StringHashMap(?*const UOp);

    const Parser = struct {
        g: *Graph,
        toks: []const Token,
        pos: usize = 0,
        lines: std.ArrayList(*const UOp) = .empty, // the top-level values, in order

        fn peek(p: *Parser) ?Token {
            return if (p.pos < p.toks.len) p.toks[p.pos] else null;
        }
        fn next(p: *Parser, what: []const u8) Error!Token {
            const tok = p.peek() orelse return p.g.fail(what);
            p.pos += 1;
            return tok;
        }
        /// The end of one value's srcs and args.
        fn atEnd(p: *Parser) bool {
            const tok = p.peek() orelse return true;
            return switch (tok.kind) {
                .rparen, .rbracket, .rbrace, .assign => true,
                else => false,
            };
        }

        /// `%name = value` lines, up to `close` or the end of the input. Its
        /// value is the last line's.
        fn scope(p: *Parser, names: *Names, close: ?TokenKind) Error!*const UOp {
            var last: ?*const UOp = null;
            while (p.peek()) |tok| {
                if (close != null and tok.kind == close.?) break;
                if (tok.kind != .assign) return p.g.fail("expected '%name ='");
                p.pos += 1;
                if (names.contains(tok.text)) return p.g.fail("a name can only be defined once");
                names.put(tok.text, null) catch @panic("out of memory"); // can't be used in its own value
                const v = try p.value(names, true);
                names.put(tok.text, v) catch @panic("out of memory");
                last = v;
                if (close == null) p.lines.append(p.g.alloc, v) catch @panic("out of memory");
            }
            if (close) |c| {
                const tok = try p.next("expected '}'");
                if (tok.kind != c) return p.g.fail("expected '}'");
            } else if (p.peek() != null) return p.g.fail("unexpected closing bracket");
            return last orelse p.g.fail("expected an assignment");
        }

        /// One value. Right after a `=` (bare), it can be an op without parentheses.
        fn value(p: *Parser, names: *Names, bare: bool) Error!*const UOp {
            const tok = try p.next("expected a value");
            switch (tok.kind) {
                .lbrace => {
                    var inner = names.clone() catch @panic("out of memory");
                    return p.scope(&inner, .rbrace);
                },
                .lparen => {
                    const op = try p.next("expected an op");
                    if (op.kind != .word) return p.g.fail("expected an op");
                    return p.expr(names, op.text, .rparen);
                },
                .lbracket => {
                    var srcs: std.ArrayList(*const UOp) = .empty;
                    while (p.peek()) |next_tok| {
                        if (next_tok.kind == .rbracket) break;
                        srcs.append(p.g.alloc, try p.value(names, false)) catch @panic("out of memory");
                    }
                    const close = try p.next("expected ']'");
                    if (close.kind != .rbracket) return p.g.fail("expected ']'");
                    return p.g.stack(srcs.items);
                },
                .ref => {
                    const v = names.get(tok.text) orelse return p.g.fail("that %name is not defined");
                    return v orelse p.g.fail("that %name is not defined yet");
                },
                .word => {
                    if (literal(p.g, tok.text)) |lit| return lit;
                    if (bare) return p.expr(names, tok.text, null);
                    if (std.meta.stringToEnum(Op, tok.text) != null) return p.g.fail("an op inside a line needs parentheses: (op ...)");
                    return p.g.fail("not a %name or a literal");
                },
                else => return p.g.fail("expected a value"),
            }
        }

        /// `op srcs key=value`, ended by `close` (or by the end of the line).
        fn expr(p: *Parser, names: *Names, name: []const u8, close: ?TokenKind) Error!*const UOp {
            const op = std.meta.stringToEnum(Op, name) orelse return p.g.fail("unknown op");
            if (op == .constant) return p.g.fail("write a literal instead");
            var srcs: std.ArrayList(*const UOp) = .empty;
            while (!p.atEnd() and p.peek().?.kind != .key) {
                srcs.append(p.g.alloc, try p.value(names, false)) catch @panic("out of memory");
            }
            var args: Args = .{};
            while (!p.atEnd()) {
                const key = try p.next("expected key=");
                if (key.kind != .key) return p.g.fail("srcs must come before key=value args");
                const v = try p.next("expected a value after key=");
                try p.setArg(&args, key.text, v.text);
            }
            if (close) |c| {
                const tok = try p.next("expected ')'");
                if (tok.kind != c) return p.g.fail("expected ')'");
            }
            return p.build(op, srcs.items, args);
        }

        fn setArg(p: *Parser, args: *Args, key: []const u8, v: []const u8) Error!void {
            if (std.mem.eql(u8, key, "slot") or std.mem.eql(u8, key, "pop")) {
                const n = std.fmt.parseInt(i64, v, 10) catch return p.g.fail("expected an int");
                const field = if (key[0] == 's') &args.slot else &args.pop;
                if (field.* != null) return p.g.fail("an arg was given twice");
                field.* = n;
            } else if (std.mem.eql(u8, key, "dtype")) {
                if (args.dtype != null) return p.g.fail("an arg was given twice");
                args.dtype = std.meta.stringToEnum(DType, v) orelse return p.g.fail("unknown dtype");
            } else if (std.mem.eql(u8, key, "addrspace")) {
                if (args.space != null) return p.g.fail("an arg was given twice");
                args.space = std.meta.stringToEnum(AddrSpace, v) orelse return p.g.fail("unknown addrspace");
            } else if (std.mem.eql(u8, key, "op")) {
                if (args.op != null) return p.g.fail("an arg was given twice");
                args.op = std.meta.stringToEnum(Op, v) orelse return p.g.fail("unknown op");
            } else return p.g.fail("unknown arg");
        }

        fn build(p: *Parser, op: Op, srcs: []const *const UOp, args: Args) Error!*const UOp {
            const g = p.g;
            const arg: Arg = switch (op) {
                .buffer, .@"extern", .param, .alloc => blk: {
                    if (srcs.len != 1) return g.fail("a buffer has one src: its shape");
                    const slot = args.slot orelse return g.fail("a buffer needs slot=");
                    const dtype = args.dtype orelse return g.fail("a buffer needs dtype=");
                    if (args.op != null or args.pop != null) return g.fail("unknown arg");
                    break :blk .{ .param = .{
                        .slot = std.math.cast(u32, slot) orelse return g.fail("slot= out of range"),
                        .dtype = dtype,
                        .space = args.space orelse .GLOBAL,
                    } };
                },
                .range => blk: {
                    const slot = args.slot orelse return g.fail("a range needs slot=");
                    if (args.dtype != null or args.op != null or args.pop != null or args.space != null) return g.fail("unknown arg");
                    break :blk .{ .int = slot };
                },
                .reduce => blk: {
                    const rop = args.op orelse return g.fail("a reduce needs op=");
                    if (args.slot != null or args.dtype != null or args.space != null) return g.fail("unknown arg");
                    break :blk .{ .reduce = .{ .op = rop, .pop = std.math.cast(u32, args.pop orelse 0) orelse return g.fail("pop= out of range") } };
                },
                .cast, .bitcast => blk: {
                    const dtype = args.dtype orelse return g.fail("a cast needs dtype=");
                    if (args.slot != null or args.op != null or args.pop != null or args.space != null) return g.fail("unknown arg");
                    break :blk .{ .dtype = dtype };
                },
                else => blk: {
                    if (args.slot != null or args.dtype != null or args.op != null or args.pop != null or args.space != null) return g.fail("unknown arg");
                    break :blk .none;
                },
            };
            return g.new(op, srcs, arg);
        }
    };

    /// A whole program: its value is the last line's.
    fn parseUir(g: *Graph, text: []const u8) Error!*const UOp {
        var p: Parser = .{ .g = g, .toks = tokenize(g.alloc, text) };
        var names = Names.init(g.alloc);
        return p.scope(&names, null);
    }

    /// Every top-level line's value, in order (to run all of a file's asserts).
    fn parseLines(g: *Graph, text: []const u8) Error![]const *const UOp {
        var p: Parser = .{ .g = g, .toks = tokenize(g.alloc, text) };
        var names = Names.init(g.alloc);
        _ = try p.scope(&names, null);
        return p.lines.items;
    }
    /// Literals are written in place: a CONST, or a STACK of CONSTs.
    fn isInline(u: *const UOp) bool {
        if (u.op == .constant) return true;
        if (u.op != .stack) return false;
        for (u.src) |s| {
            if (s.op != .constant) return false;
        }
        return true;
    }

    fn writeLiteral(u: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (u.arg) {
            .int => |v| try w.print("{d}", .{v}),
            .boolean => |v| try w.writeAll(if (v) "true" else "false"),
            .float => |v| {
                if (std.math.isNan(v)) return w.writeAll("nan");
                if (std.math.isInf(v)) return w.writeAll(if (v > 0) "inf" else "-inf");
                // every f64 written out in full fits in 512 characters (1e308
                // has 309 digits; the smallest ones about 330)
                var buf: [512]u8 = undefined;
                const digits = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
                try w.writeAll(digits);
                // 100.0 must not come back as the int 100
                if (std.mem.indexOfAny(u8, digits, ".e") == null) try w.writeAll(".0");
            },
            else => unreachable,
        }
    }

    const Ids = std.AutoHashMap(*const UOp, usize);

    fn writeSrc(u: *const UOp, ids: *const Ids, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (ids.get(u)) |id| return w.print("%{d}", .{id});
        if (u.op == .constant) return writeLiteral(u, w);
        // an inline STACK: [a b c]
        try w.writeAll("[");
        for (u.src, 0..) |s, i| {
            if (i > 0) try w.writeAll(" ");
            try writeSrc(s, ids, w);
        }
        try w.writeAll("]");
    }

    fn writeArgs(u: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (u.op) {
            .buffer, .@"extern", .param, .alloc => {
                try w.print(" slot={d} dtype={s}", .{ u.arg.param.slot, @tagName(u.arg.param.dtype) });
                // GLOBAL is the default, so only ALU is written
                if (u.arg.param.space != .GLOBAL) try w.print(" addrspace={s}", .{@tagName(u.arg.param.space)});
            },
            .range => try w.print(" slot={d}", .{u.arg.int}),
            .cast, .bitcast => try w.print(" dtype={s}", .{@tagName(u.arg.dtype)}),
            .reduce => {
                try w.print(" op={s}", .{@tagName(u.arg.reduce.op)});
                if (u.arg.reduce.pop != 0) try w.print(" pop={d}", .{u.arg.reduce.pop});
            },
            else => {},
        }
    }

    /// One line per UOp: %id = op srcs key=value. (tinygrad: render_uir)
    fn printUir(g: *Graph, root: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var ids = Ids.init(g.alloc);
        for (toposort(g, root, true)) |u| {
            if (isInline(u)) continue;
            const id = ids.count();
            try w.print("%{d} = {s}", .{ id, @tagName(u.op) });
            for (u.src) |s| {
                try w.writeAll(" ");
                try writeSrc(s, &ids, w);
            }
            try writeArgs(u, w);
            try w.writeAll("\n");
            ids.put(u, id) catch @panic("out of memory");
        }
        // a root that is a literal has no line of its own: give it one
        if (isInline(root)) {
            try w.print("%{d} = ", .{ids.count()});
            try writeSrc(root, &ids, w);
            try w.writeAll("\n");
        }
    }
    const Value = struct {
        dtype: DType,
        shape: []const usize,
        data: []f64,

        fn scalar(v: Value) f64 {
            std.debug.assert(v.data.len == 1);
            return v.data[0];
        }
    };

    const RunError = Error || error{ AssertFailed, OutOfBounds, Unbound };

    /// Where a read or a write goes: a whole buffer, or one element of it.
    const Place = struct { buf: *const UOp, mem: []f64, offset: usize, whole: bool };

    const Interp = struct {
        g: *Graph,
        memory: std.AutoHashMap(*const UOp, []f64), //   each BUFFER's and ALLOC's numbers
        loops: std.AutoHashMap(*const UOp, i64), //      the current value of each running RANGE
        fixed: std.AutoHashMap(*const UOp, Value), //    values no running RANGE can change
        varying: std.AutoHashMap(*const UOp, Value), //  values in the current loop step
        open: std.AutoHashMap(*const UOp, []const *const UOp),
        why: []const u8 = "",

        fn init(g: *Graph) Interp {
            return .{
                .g = g,
                .memory = .init(g.alloc),
                .loops = .init(g.alloc),
                .fixed = .init(g.alloc),
                .varying = .init(g.alloc),
                .open = .init(g.alloc),
            };
        }

        fn fail(it: *Interp, err: RunError, why: []const u8) RunError {
            it.why = why;
            return err;
        }

        /// The numbers of a BUFFER, EXTERN or ALLOC: zeros, the first time.
        fn storage(it: *Interp, buf: *const UOp) []f64 {
            const gop = it.memory.getOrPut(buf) catch @panic("out of memory");
            if (!gop.found_existing) {
                gop.value_ptr.* = it.g.alloc.alloc(f64, prod(buf.shape)) catch @panic("out of memory");
                @memset(gop.value_ptr.*, 0);
            }
            return gop.value_ptr.*;
        }

        /// The RANGEs u depends on that nothing has closed. (tinygrad: UOp.ranges)
        fn openRanges(it: *Interp, u: *const UOp) []const *const UOp {
            if (it.open.get(u)) |r| return r;
            var out: std.ArrayList(*const UOp) = .empty;
            if (u.op == .range) out.append(it.g.alloc, u) catch @panic("out of memory");
            for (u.src, 0..) |s, i| {
                if (u.op == .call and i == 0) continue; // a CALL's body is its own world
                for (it.openRanges(s)) |r| {
                    if (std.mem.indexOfScalar(*const UOp, out.items, r) == null) out.append(it.g.alloc, r) catch @panic("out of memory");
                }
            }
            // END, STAGE and a REDUCE over ranges close the ranges in src[1..]
            const closes = u.op == .end or u.op == .stage or (u.op == .reduce and u.src.len > 1);
            if (closes) {
                var i: usize = 0;
                while (i < out.items.len) {
                    if (std.mem.indexOfScalar(*const UOp, u.src[1..], out.items[i]) != null) {
                        _ = out.orderedRemove(i);
                    } else i += 1;
                }
            }
            it.open.put(u, out.items) catch @panic("out of memory");
            return out.items;
        }

        fn eval(it: *Interp, u: *const UOp) RunError!Value {
            if (it.fixed.get(u)) |v| return v;
            if (it.varying.get(u)) |v| return v;
            const v = try it.compute(u);
            const memo = if (it.openRanges(u).len == 0) &it.fixed else &it.varying;
            memo.put(u, v) catch @panic("out of memory");
            return v;
        }

        fn alloc(it: *Interp, dtype: DType, shape: []const usize) Value {
            const data = it.g.alloc.alloc(f64, prod(shape)) catch @panic("out of memory");
            return .{ .dtype = dtype, .shape = shape, .data = data };
        }

        fn void_(it: *Interp) Value {
            return it.alloc(.void, &.{});
        }

        /// Run the ranges' loops: set each to its next value, the innermost
        /// first. False when they've all been through every value.
        fn step(it: *Interp, ranges: []const *const UOp, counters: []i64) bool {
            it.varying.clearRetainingCapacity();
            var k = ranges.len;
            while (k > 0) {
                k -= 1;
                counters[k] += 1;
                if (counters[k] < ranges[k].src[0].intValue().?) {
                    it.setLoops(ranges, counters);
                    return true;
                }
                counters[k] = 0;
            }
            for (ranges) |r| _ = it.loops.remove(r);
            return false;
        }

        /// Start the loops over `ranges`. False if some range is empty.
        fn startLoops(it: *Interp, ranges: []const *const UOp, counters: []i64) RunError!bool {
            @memset(counters, 0);
            for (ranges) |r| {
                // (a constant here would mean "no loop at all": an easy slip
                // when an axis of size 1 was given the index 0, and one that
                // would otherwise silently run nothing)
                if (r.op != .range) return it.fail(error.Spec, "END and REDUCE loop over RANGEs, and only RANGEs");
                if (r.src[0].intValue().? <= 0) return false;
            }
            it.varying.clearRetainingCapacity();
            it.setLoops(ranges, counters);
            return true;
        }

        fn setLoops(it: *Interp, ranges: []const *const UOp, counters: []const i64) void {
            for (ranges, counters) |r, c| it.loops.put(r, c) catch @panic("out of memory");
        }

        /// Where a read or write of u goes, or null if u isn't memory at all.
        fn place(it: *Interp, u: *const UOp) RunError!?Place {
            switch (u.op) {
                .buffer, .@"extern", .alloc => return .{ .buf = u, .mem = it.storage(u), .offset = 0, .whole = true },
                .after => {
                    for (u.src[1..]) |dep| _ = try it.eval(dep); // the stores happen first
                    return it.place(u.src[0]);
                },
                .index => {
                    const base = (try it.place(u.src[0])) orelse return null; // indexing a value, not memory
                    if (u.src.len != 2 or !base.whole) return it.fail(error.Spec, "index a buffer with exactly one int");
                    const at = try it.eval(u.src[1]);
                    if (at.data.len != 1) return it.fail(error.Spec, "memory is indexed with one int, not a tensor of them");
                    const i = at.scalar();
                    if (i < 0 or i >= @as(f64, @floatFromInt(base.mem.len))) return it.fail(error.OutOfBounds, "an INDEX outside its buffer");
                    return .{ .buf = base.buf, .mem = base.mem, .offset = @intFromFloat(i), .whole = false };
                },
                .param => return it.fail(error.Unbound, "a PARAM outside its CALL"),
                else => return null,
            }
        }

        fn read(it: *Interp, p: Place) Value {
            const dtype = p.buf.arg.param.dtype;
            if (p.whole) {
                const v = it.alloc(dtype, p.buf.shape);
                @memcpy(v.data, p.mem);
                return v;
            }
            const v = it.alloc(dtype, &.{});
            v.data[0] = p.mem[p.offset];
            return v;
        }

        /// STORE value into target, committed to the buffer's dtype.
        fn write(it: *Interp, target: *const UOp, value: Value) RunError!void {
            const p = (try it.place(target)) orelse return it.fail(error.Spec, "a STORE needs a buffer, or an INDEX into one");
            const n = if (p.whole) p.mem.len else 1;
            if (value.data.len != n) return it.fail(error.Spec, "a STORE's value doesn't fit its target");
            for (value.data, 0..) |x, i| p.mem[p.offset + i] = fit(p.buf.arg.param.dtype, x);
        }

        fn compute(it: *Interp, u: *const UOp) RunError!Value {
            switch (u.op) {
                .constant => {
                    const v = it.alloc(u.dtype, &.{});
                    v.data[0] = switch (u.arg) {
                        .int => |x| @floatFromInt(x),
                        .float => |x| x,
                        .boolean => |x| if (x) 1 else 0,
                        else => unreachable,
                    };
                    return v;
                },
                .range => {
                    const i = it.loops.get(u) orelse return it.fail(error.Unbound, "a RANGE outside its loop");
                    const v = it.alloc(.weakint, &.{});
                    v.data[0] = @floatFromInt(i);
                    return v;
                },
                .param => return it.fail(error.Unbound, "a PARAM outside its CALL"),
                .call => return it.eval(try inlineCall(it.g, u)),
                .buffer, .@"extern", .alloc, .after, .load => {
                    const target = if (u.op == .load) u.src[0] else u;
                    if (try it.place(target)) |p| return it.read(p);
                    // not memory (place() has run an AFTER's deps): the value underneath
                    return it.eval(u.src[0]);
                },
                .index => {
                    if (try it.place(u)) |p| return it.read(p);
                    return it.indexValue(u);
                },
                .store => {
                    try it.write(u.src[0], try it.eval(u.src[1]));
                    return it.void_();
                },
                .end => {
                    const ranges = u.src[1..];
                    const counters = it.g.alloc.alloc(i64, ranges.len) catch @panic("out of memory");
                    if (try it.startLoops(ranges, counters)) {
                        while (true) {
                            _ = try it.eval(u.src[0]);
                            if (!it.step(ranges, counters)) break;
                        }
                    }
                    return it.void_();
                },
                .sink => {
                    for (u.src) |s| _ = try it.eval(s);
                    return it.void_();
                },
                .assert => {
                    const got = try it.eval(u.src[0]);
                    const want = try it.eval(u.src[1]);
                    if (!sameShape(got.shape, want.shape)) return it.fail(error.AssertFailed, "assert: the shapes differ");
                    for (got.data, want.data) |a, b| {
                        // compare as the actual dtype: the literal 0.1 is an f32's 0.1 here
                        const same = a == fit(got.dtype, b) or (std.math.isNan(a) and std.math.isNan(b));
                        if (!same) return it.fail(error.AssertFailed, "assert: the values differ");
                    }
                    return it.void_();
                },
                .stack => {
                    const v = it.alloc(u.dtype, u.shape);
                    var at: usize = 0;
                    for (u.src) |s| {
                        const x = try it.eval(s);
                        for (x.data) |d| {
                            v.data[at] = fit(u.dtype, d);
                            at += 1;
                        }
                    }
                    return v;
                },
                .where => {
                    // a scalar condition is a GATE: only the side it picks runs, like
                    // C's ?:. A padded read, WHERE(valid, x[i - 1], 0), must not read
                    // x[-1] where it isn't valid. (tinygrad gates the load itself.)
                    const c = try it.eval(u.src[0]);
                    if (u.shape.len == 0) {
                        const picked = try it.eval(if (c.scalar() != 0) u.src[1] else u.src[2]);
                        const v = it.alloc(u.dtype, u.shape);
                        v.data[0] = fit(u.dtype, picked.scalar());
                        return v;
                    }
                    return it.elementwise(u);
                },
                .cast, .bitcast, .recip, .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne => return it.elementwise(u),

                .reshape, .expand, .permute, .pad, .shrink => return evalMovement(it, u, try it.eval(u.src[0])),
                .reduce => return evalReduce(it, u),
                .stage => {
                    // the value of src[0] at every value of the ranges, stacked in front
                    const ranges = u.src[1..];
                    const v = it.alloc(u.dtype, u.shape);
                    const counters = it.g.alloc.alloc(i64, ranges.len) catch @panic("out of memory");
                    var at: usize = 0;
                    if (try it.startLoops(ranges, counters)) {
                        while (true) {
                            const x = try it.eval(u.src[0]);
                            @memcpy(v.data[at .. at + x.data.len], x.data);
                            at += x.data.len;
                            if (!it.step(ranges, counters)) break;
                        }
                    }
                    return v;
                },
            }
        }

        /// An ALU op, element by element (183).
        fn elementwise(it: *Interp, u: *const UOp) RunError!Value {
            var srcs: [3]Value = undefined;
            for (u.src, 0..) |s, i| srcs[i] = try it.eval(s);
            const v = it.alloc(u.dtype, u.shape);
            for (v.data, 0..) |*d, j| {
                var args: [3]f64 = undefined;
                for (srcs[0..u.src.len], 0..) |s, i| args[i] = s.data[j];
                d.* = switch (u.op) {
                    .cast => castValue(args[0], u.dtype),
                    .bitcast => bitcastValue(args[0], u.src[0].dtype, u.dtype),
                    else => execAlu(u.op, u.dtype, args[0..u.src.len]),
                };
            }
            return v;
        }

        /// INDEX into a value (not memory): pops leading axes. An index that is
        /// itself a tensor gathers, its shape coming first (182).
        fn indexValue(it: *Interp, u: *const UOp) RunError!Value {
            const x = try it.eval(u.src[0]);
            const idx = u.src[1..];
            const v = it.alloc(u.dtype, u.shape);
            const inner = prod(x.shape[idx.len..]);
            var vals = it.g.alloc.alloc(Value, idx.len) catch @panic("out of memory");
            var front: usize = 1;
            for (idx, 0..) |s, j| {
                vals[j] = try it.eval(s);
                front *= vals[j].data.len;
            }
            for (0..front) |f| {
                var rem = f;
                var offset: usize = 0;
                var stride = inner;
                var j = idx.len;
                while (j > 0) {
                    j -= 1;
                    const n = vals[j].data.len;
                    const i = vals[j].data[rem % n];
                    rem /= n;
                    if (i < 0 or i >= @as(f64, @floatFromInt(x.shape[j]))) return it.fail(error.OutOfBounds, "an INDEX outside its tensor");
                    offset += @as(usize, @intFromFloat(i)) * stride;
                    stride *= x.shape[j];
                }
                @memcpy(v.data[f * inner .. (f + 1) * inner], x.data[offset .. offset + inner]);
            }
            return v;
        }
    };

    /// Run a program: each ASSERT, in order, and then the last line. The other
    /// lines are just definitions: they run when something uses them. (A bare
    /// RANGE has no value outside its loop, nor a PARAM outside its CALL.)
    /// A failure's reason is in it.why, or it.g.why if the spec rejected it.
    fn runUir(it: *Interp, text: []const u8) RunError!void {
        const lines = try parseLines(it.g, text);
        for (lines, 0..) |line, i| {
            if (line.op == .assert or i == lines.len - 1) _ = try it.eval(line);
        }
    }
    /// A flat position as an index, for a row-major shape (008).
    fn unravel(pos: usize, shape: []const usize, idx: []usize) void {
        var rem = pos;
        var k = shape.len;
        while (k > 0) {
            k -= 1;
            idx[k] = rem % shape[k];
            rem /= shape[k];
        }
    }

    /// An index as a flat position, for a row-major shape (007).
    fn ravel(idx: []const usize, shape: []const usize) usize {
        var pos: usize = 0;
        for (idx, shape) |i, s| pos = pos * s + i;
        return pos;
    }

    fn evalMovement(it: *Interp, u: *const UOp, x: Value) RunError!Value {
        const g = it.g;
        const v = it.alloc(u.dtype, u.shape);
        const idx = g.alloc.alloc(usize, @max(u.shape.len, x.shape.len)) catch @panic("out of memory");
        switch (u.op) {
            .reshape => @memcpy(v.data, x.data), // row-major order doesn't move
            .expand => {
                // new axes in front: all of x, once per position of the new axes
                const n = x.data.len;
                if (n == 0) return v;
                for (0..v.data.len / n) |rep| {
                    @memcpy(v.data[rep * n .. (rep + 1) * n], x.data);
                }
            },
            .permute => {
                const perm = try g.asInts(u.src[1]);
                const in_idx = g.alloc.alloc(usize, perm.len) catch @panic("out of memory");
                for (v.data, 0..) |*d, pos| {
                    unravel(pos, u.shape, idx[0..u.shape.len]);
                    // output axis i is input axis perm[i]
                    for (perm, 0..) |axis, i| in_idx[axis] = idx[i];
                    d.* = x.data[ravel(in_idx, x.shape)];
                }
            },
            .pad => {
                const offsets = try g.asInts(u.src[1]);
                @memset(v.data, 0);
                for (x.data, 0..) |d, pos| {
                    unravel(pos, x.shape, idx[0..x.shape.len]);
                    for (idx[0..x.shape.len], offsets) |*i, off| i.* += off;
                    v.data[ravel(idx[0..u.shape.len], u.shape)] = d;
                }
            },
            .shrink => {
                const offsets = try g.asInts(u.src[1]);
                for (v.data, 0..) |*d, pos| {
                    unravel(pos, u.shape, idx[0..u.shape.len]);
                    for (idx[0..u.shape.len], offsets) |*i, off| i.* += off;
                    d.* = x.data[ravel(idx[0..x.shape.len], x.shape)];
                }
            },
            else => unreachable,
        }
        return v;
    }

    /// Where a REDUCE starts. (tinygrad: identity_element)
    fn identity(op: Op, dtype: DType) f64 {
        return switch (op) {
            .add => 0,
            .mul => 1,
            .max => switch (dtype) {
                .i32 => -2147483648,
                .bool => 0,
                else => -std.math.inf(f64),
            },
            else => unreachable,
        };
    }

    /// The same, as a literal of the dtype a buffer of `dtype` would have (181).
    fn identityConst(g: *Graph, op: Op, dtype: DType) *const UOp {
        const d = commit(dtype);
        const v = identity(op, d);
        return if (d.isFloat()) g.float(v) else g.int(@intFromFloat(v));
    }

    /// REDUCE: pop leading axes off a tensor, or combine src[0] over the
    /// values of the ranges src[1..] (after rangeify).
    fn evalReduce(it: *Interp, u: *const UOp) RunError!Value {
        const op = u.arg.reduce.op;
        const v = it.alloc(u.dtype, u.shape);
        @memset(v.data, identity(op, u.dtype));
        if (u.src.len == 1) {
            const x = try it.eval(u.src[0]);
            // the leading axes go; what's left is the last v.data.len of each block
            const kept = v.data.len;
            for (x.data, 0..) |d, pos| {
                const j = pos % kept;
                v.data[j] = execAlu(op, u.dtype, &.{ v.data[j], d });
            }
            return v;
        }
        const ranges = u.src[1..];
        const counters = it.g.alloc.alloc(i64, ranges.len) catch @panic("out of memory");
        if (try it.startLoops(ranges, counters)) {
            while (true) {
                const x = try it.eval(u.src[0]);
                for (v.data, x.data) |*acc, d| acc.* = execAlu(op, u.dtype, &.{ acc.*, d });
                if (!it.step(ranges, counters)) break;
            }
        }
        return v;
    }
    fn isConst(u: *const UOp, v: i64) bool {
        return u.intValue() == v;
    }

    fn isTrue(u: *const UOp) bool {
        return u.op == .constant and u.arg == .boolean and u.arg.boolean;
    }

    /// If u is a * c (or c * a) for the constant c, a.
    fn timesConst(u: *const UOp, c: i64) ?*const UOp {
        if (u.op != .mul) return null;
        if (isConst(u.src[1], c)) return u.src[0];
        if (isConst(u.src[0], c)) return u.src[1];
        return null;
    }

    /// One simplification of u, or null if none applies. (072's rules, on UOps.)
    fn simplifyOnce(g: *Graph, u: *const UOp) Error!?*const UOp {
        // constant folding: an ALU op of literals is a literal
        if (u.op.isAlu() and u.op != .cast and u.op != .bitcast and u.src.len > 0) {
            var all_const = true;
            var args: [3]f64 = undefined;
            for (u.src, 0..) |s, i| {
                if (s.op != .constant) {
                    all_const = false;
                    break;
                }
                args[i] = constValue(s);
            }
            if (all_const) {
                const v = execAlu(u.op, u.dtype, args[0..u.src.len]);
                return switch (u.dtype) {
                    .bool => g.boolean(v != 0),
                    .weakint => g.int(@intFromFloat(v)),
                    .weakfloat => g.float(v),
                    else => null, // a strong dtype: tinygrad keeps the CAST; so do we
                };
            }
        }
        // a comparison bounds can decide, and a WHERE on a constant (185)
        if (u.op == .cmplt) {
            const b = bounds(u);
            if (b[0] == b[1]) return g.boolean(b[0] == 1);
        }
        if (u.op == .where and u.src[0].op == .constant) return if (constValue(u.src[0]) == 1) u.src[1] else u.src[2];
        switch (u.op) {
            .add => {
                if (isConst(u.src[1], 0)) return u.src[0];
                if (isConst(u.src[0], 0)) return u.src[1];
                // (x + c1) + c2 -> x + (c1 + c2)
                if (u.src[1].intValue()) |c2| if (u.src[0].op == .add) if (u.src[0].src[1].intValue()) |c1|
                    return try g.add(u.src[0].src[0], g.int(c1 + c2));
            },
            .mul => {
                if (u.dtype == .bool) {
                    if (isTrue(u.src[0])) return u.src[1]; // true AND x
                    if (isTrue(u.src[1])) return u.src[0];
                }
                if (isConst(u.src[1], 1)) return u.src[0];
                if (isConst(u.src[0], 1)) return u.src[1];
                if (isConst(u.src[1], 0) or isConst(u.src[0], 0)) return g.int(0);
            },
            .div, .mod => {
                const c = u.src[1].intValue() orelse return null;
                if (c <= 0) return null;
                const x = u.src[0];
                if (c == 1) return if (u.op == .div) x else g.int(0);
                const b = bounds(x);
                const cf: f64 = @floatFromInt(c);
                if (b[0] >= 0 and b[1] < cf) return if (u.op == .div) g.int(0) else x;
                if (timesConst(x, c)) |a| return if (u.op == .div) a else g.int(0);
                if (x.op == .add) {
                    for (0..2) |side| {
                        // (a*c + y) DIV c -> a + y DIV c, and (a*c + y) MOD c -> y MOD c
                        const a = timesConst(x.src[side], c) orelse continue;
                        const y = x.src[1 - side];
                        if (u.op == .mod) return try g.alu(.mod, &.{ y, u.src[1] });
                        return try g.add(a, try g.alu(.div, &.{ y, u.src[1] }));
                    }
                }
            },
            else => {},
        }
        return null;
    }

    /// Simplify a whole graph: bottom-up, each node until no rule fires (025).
    fn symbolic(g: *Graph, root: *const UOp) Error!*const UOp {
        var done = Subst.init(g.alloc);
        return simplifyNode(g, root, &done);
    }

    fn simplifyNode(g: *Graph, u: *const UOp, done: *Subst) Error!*const UOp {
        if (done.get(u)) |d| return d;
        const src = g.alloc.alloc(*const UOp, u.src.len) catch @panic("out of memory");
        for (u.src, src) |s, *n| n.* = try simplifyNode(g, s, done);
        var cur = try g.new(u.op, src, u.arg);
        while (try simplifyOnce(g, cur)) |next| cur = try simplifyNode(g, next, done);
        done.put(u, cur) catch @panic("out of memory");
        return cur;
    }
    /// One step up through a movement op: the index into its input, and when
    /// that index is valid at all.
    const Mapped = struct { idx: []const *const UOp, valid: *const UOp };

    /// a AND b, for bools: that's MUL (183).
    fn and_(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.mul(a, b);
    }

    fn applyMovement(g: *Graph, u: *const UOp, out: []const *const UOp, valid: *const UOp) Error!Mapped {
        const in_shape = u.src[0].shape;
        var in = g.alloc.alloc(*const UOp, in_shape.len) catch @panic("out of memory");
        var ok = valid;
        switch (u.op) {
            .shrink => {
                const offsets = try g.asInts(u.src[1]);
                for (in, out, offsets) |*i, o, off| i.* = try g.add(o, g.int(@intCast(off)));
            },
            .permute => {
                const perm = try g.asInts(u.src[1]);
                for (perm, 0..) |axis, i| in[axis] = out[i];
            },
            .expand => {
                const front = try g.asInts(u.src[1]);
                // (a copy: `in` is simplified in place below, and `out` is the caller's)
                in = g.alloc.dupe(*const UOp, out[front.len..]) catch @panic("out of memory");
            },
            .pad => {
                const offsets = try g.asInts(u.src[1]);
                for (in, out, offsets, in_shape) |*i, o, off, n| {
                    const lo: i64 = @intCast(off);
                    const hi: i64 = @intCast(off + n);
                    i.* = try g.add(o, g.int(-lo));
                    // valid where off <= o < off + n, written with CMPLT only: off - 1 < o
                    const inside = try and_(g, try g.cmplt(g.int(lo - 1), o), try g.cmplt(o, g.int(hi)));
                    ok = try and_(g, ok, inside);
                }
            },
            .reshape => {
                // flatten over the output shape...
                var flat = g.int(0);
                for (out, 0..) |o, k| flat = try g.add(flat, try g.mul(o, g.int(@intCast(prod(u.shape[k + 1 ..])))));
                // ...and unflatten over the input's
                for (in, 0..) |*i, k| {
                    const q = try g.alu(.div, &.{ flat, g.int(@intCast(prod(in_shape[k + 1 ..]))) });
                    i.* = try g.alu(.mod, &.{ q, g.int(@intCast(in_shape[k])) });
                }
            },
            else => unreachable,
        }
        for (in) |*i| i.* = try symbolic(g, i.*);
        return .{ .idx = in, .valid = try symbolic(g, ok) };
    }
    const Ranges = struct { in: []const *const UOp, out: []const *const UOp };

    const Rangeify = struct {
        g: *Graph,
        realize: std.AutoArrayHashMapUnmanaged(*const UOp, void) = .empty, // the values that get a buffer: one kernel each
        ranges: std.AutoHashMap(*const UOp, Ranges),
        slot: i64 = 0,

        fn init(g: *Graph) Rangeify {
            return .{ .g = g, .ranges = .init(g.alloc) };
        }

        /// One new RANGE per axis, or 0 for an axis of size 1. (tinygrad: new_range)
        fn fresh(rf: *Rangeify, shape: []const usize) []const *const UOp {
            const out = rf.g.alloc.alloc(*const UOp, shape.len) catch @panic("out of memory");
            for (out, shape) |*r, n| {
                if (n == 1) {
                    r.* = rf.g.int(0);
                } else {
                    r.* = rf.g.range(n, rf.slot);
                    rf.slot += 1;
                }
            }
            return out;
        }

        fn sameRanges(a: []const *const UOp, b: []const *const UOp) bool {
            return std.mem.eql(*const UOp, a, b);
        }

        /// Run rangeify over the graph under `sink`, whose srcs are the outputs.
        fn walk(rf: *Rangeify, sink: *const UOp) Error!void {
            const g = rf.g;
            const order = toposort(g, sink, false);
            // who reads each UOp as data (not a movement op's shape arguments)
            var consumers = std.AutoHashMap(*const UOp, std.ArrayList(*const UOp)).init(g.alloc);
            for (order) |c| {
                const data = if (c.op.isMovement() or c.op == .reduce) c.src[0..1] else c.src;
                for (data) |s| {
                    const gop = consumers.getOrPut(s) catch @panic("out of memory");
                    if (!gop.found_existing) gop.value_ptr.* = .empty;
                    gop.value_ptr.append(g.alloc, c) catch @panic("out of memory");
                }
            }
            for (sink.src) |out| rf.realize.put(g.alloc, out, {}) catch @panic("out of memory");

            var ending = std.AutoHashMap(*const UOp, bool).init(g.alloc);
            var i = order.len;
            while (i > 0) {
                i -= 1;
                const x = order[i];
                switch (x.op) {
                    .sink, .constant, .buffer, .@"extern", .param => continue, // no loops of their own
                    else => {},
                }
                const users = if (consumers.get(x)) |c| c.items else &.{};
                var end = false;
                for (users) |c| end = end or (ending.get(c) orelse false);
                var seen: std.ArrayList([]const *const UOp) = .empty;
                for (users) |c| {
                    if (rf.ranges.get(c)) |r| seen.append(g.alloc, r.in) catch @panic("out of memory");
                }

                var out: []const *const UOp = undefined;
                if (rf.realize.contains(x)) {
                    out = rf.fresh(x.shape);
                    end = false;
                } else if (seen.items.len == 0) {
                    continue; // nothing reads it with ranges: e.g. a shape argument
                } else if (seen.items.len == 1) {
                    out = seen.items[0];
                } else {
                    var agree = true;
                    for (seen.items[1..]) |s| agree = agree and sameRanges(s, seen.items[0]);
                    if (agree) {
                        out = seen.items[0];
                    } else {
                        rf.realize.put(g.alloc, x, {}) catch @panic("out of memory");
                        out = rf.fresh(x.shape);
                    }
                }

                // reused across a broadcast's loops: compute it once instead
                const computes = x.op.isAlu() or x.op == .reduce;
                if (end and computes) {
                    end = false;
                    rf.realize.put(g.alloc, x, {}) catch @panic("out of memory");
                    out = rf.fresh(x.shape);
                }

                var in = out;
                if (x.op.isMovement()) in = (try applyMovement(g, x, out, g.boolean(true))).idx;
                if (x.op == .stack) in = out[1..]; // the leading range picks the src; srcs get the rest
                if (x.op == .reduce) {
                    const popped = x.src[0].shape[0..x.arg.reduce.pop];
                    in = std.mem.concat(g.alloc, *const UOp, &.{ rf.fresh(popped), out }) catch @panic("out of memory");
                }
                // an EXPAND whose new axes are real loops ends here
                if (x.op == .expand) {
                    const front = (try g.asInts(x.src[1])).len;
                    for (out[0..front]) |r| {
                        if (r.op == .range) end = true;
                    }
                }
                ending.put(x, end) catch @panic("out of memory");
                rf.ranges.put(x, .{ .in = in, .out = out }) catch @panic("out of memory");
            }
        }
    };
    /// The flat position of an index into a row-major shape, simplified.
    fn flatIndex(g: *Graph, idx: []const *const UOp, shape: []const usize) Error!*const UOp {
        var flat = g.int(0);
        for (idx, 0..) |i, k| flat = try g.add(flat, try g.mul(i, g.int(@intCast(prod(shape[k + 1 ..])))));
        return symbolic(g, flat);
    }

    /// Where element idx of x lives in buf: buf itself for a scalar, else an INDEX.
    fn element(g: *Graph, buf: *const UOp, idx: []const *const UOp, shape: []const usize) Error!*const UOp {
        if (shape.len == 0) return buf;
        return g.index(buf, &.{try flatIndex(g, idx, shape)});
    }

    fn zeroOf(g: *Graph, dtype: DType) *const UOp {
        return if (dtype.isFloat()) g.float(0) else if (dtype == .bool) g.boolean(false) else g.int(0);
    }

    const Lower = struct {
        g: *Graph,
        rf: *Rangeify,
        filled: std.AutoHashMap(*const UOp, *const UOp), // realized value -> AFTER(its buffer, its kernel)
        kernels: std.ArrayList(*const UOp) = .empty, //       each kernel, in order: its END, or its bare STORE if it has no loops
        slot: u32 = 100, //                                  slots for new buffers (inputs use small ones)

        fn init(g: *Graph, rf: *Rangeify) Lower {
            return .{ .g = g, .rf = rf, .filled = .init(g.alloc) };
        }

        /// The scalar value of x at index idx (one index per axis of x).
        fn at(lw: *Lower, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
            const g = lw.g;
            if (lw.filled.get(x)) |buf| return element(g, buf, idx, x.shape);
            return lw.compute(x, idx);
        }

        /// Like at(), but x's own value, never its buffer: for x's own kernel.
        fn compute(lw: *Lower, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
            const g = lw.g;
            switch (x.op) {
                .constant => return x,
                .buffer, .@"extern" => return element(g, x, idx, x.shape),
                .stack => {
                    // pick a src by the leading index: a chain of WHEREs (tinygrad builds a tree)
                    var v = try lw.at(x.src[x.src.len - 1], idx[1..]);
                    var k = x.src.len - 1;
                    while (k > 0) {
                        k -= 1;
                        v = try g.where(try g.cmplt(idx[0], g.int(@intCast(k + 1))), try lw.at(x.src[k], idx[1..]), v);
                    }
                    return v;
                },
                .reshape, .permute, .expand, .shrink, .pad => {
                    const m = try applyMovement(g, x, idx, g.boolean(true));
                    const inner = try lw.at(x.src[0], m.idx);
                    if (m.valid == g.boolean(true)) return inner;
                    return g.where(m.valid, inner, zeroOf(g, x.dtype));
                },
                .reduce => {
                    // the loops 192 made for the axes it pops (fresh ones if it never got any)
                    const pop = x.arg.reduce.pop;
                    const loops = if (lw.rf.ranges.get(x)) |r| r.in[0..pop] else lw.rf.fresh(x.src[0].shape[0..pop]);
                    const inner = try lw.at(x.src[0], std.mem.concat(g.alloc, *const UOp, &.{ loops, idx }) catch @panic("out of memory"));
                    var srcs: std.ArrayList(*const UOp) = .empty;
                    srcs.append(g.alloc, inner) catch @panic("out of memory");
                    for (loops) |r| if (r.op == .range) srcs.append(g.alloc, r) catch @panic("out of memory");
                    return g.new(.reduce, srcs.items, .{ .reduce = .{ .op = x.arg.reduce.op, .pop = 0 } });
                },
                else => {
                    if (!x.op.isAlu()) return g.fail("can't lower this op");
                    const src = g.alloc.alloc(*const UOp, x.src.len) catch @panic("out of memory");
                    for (x.src, src) |s, *n| n.* = try lw.at(s, idx);
                    return g.new(x.op, src, x.arg);
                },
            }
        }

        /// One kernel: loops over x's ranges, storing every element of x into
        /// a new buffer (slots count up from `slot`). END closes the real
        /// loops only: a size-1 axis has the constant 0 for its index, which
        /// is no loop, and a kernel with no loops at all is just its STORE.
        /// The kernel goes on `kernels`, and `filled` maps x to AFTER(buffer,
        /// kernel), which later kernels read x through.
        fn kernel(lw: *Lower, x: *const UOp) Error!void {
            const g = lw.g;
            const ranges = (lw.rf.ranges.get(x) orelse return g.fail("an output must be computed: a bare buffer or literal has no kernel")).out;
            const size: ?usize = if (x.shape.len == 0) null else prod(x.shape);
            const buf = g.local(lw.slot, commit(x.dtype), size);
            lw.slot += 1;
            const st = try g.store(try element(g, buf, ranges, x.shape), try lw.compute(x, ranges));
            var loops: std.ArrayList(*const UOp) = .empty;
            for (ranges) |r| if (r.op == .range) loops.append(g.alloc, r) catch @panic("out of memory");
            const done = if (loops.items.len == 0) st else try g.end(st, loops.items);
            lw.kernels.append(g.alloc, done) catch @panic("out of memory");
            lw.filled.put(x, try g.after(buf, &.{done})) catch @panic("out of memory");
        }

        /// Every realized value under sink gets its kernel, producers first.
        /// The result: each output, read from its buffer after its kernel.
        fn run(lw: *Lower, sink: *const UOp) Error!*const UOp {
            for (toposort(lw.g, sink, false)) |x| {
                if (lw.rf.realize.contains(x)) try lw.kernel(x);
            }
            const outs = lw.g.alloc.alloc(*const UOp, sink.src.len) catch @panic("out of memory");
            for (sink.src, outs) |s, *o| o.* = lw.filled.get(s).?;
            return lw.g.sink(outs);
        }
    };

    /// Rangeify a tensor graph: decide the buffers (192), then write the kernels.
    fn rangeify(g: *Graph, outputs: []const *const UOp) Error!Lower {
        const rf = g.alloc.create(Rangeify) catch @panic("out of memory");
        rf.* = Rangeify.init(g);
        const sink = try g.sink(outputs);
        try rf.walk(sink);
        var lw = Lower.init(g, rf);
        _ = try lw.run(sink);
        return lw;
    }
    /// Does x (a realized value) deserve its buffer? (tinygrad: remove_bufferize)
    fn keepBuffer(rf: *Rangeify, x: *const UOp) bool {
        const g = rf.g;
        var buffers = std.AutoHashMap(*const UOp, void).init(g.alloc);
        var reduces: std.ArrayList(*const UOp) = .empty;
        // what x is computed from, down to buffers and other realized values
        var stack: std.ArrayList(*const UOp) = .empty;
        var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
        stack.append(g.alloc, x) catch @panic("out of memory");
        while (stack.pop()) |u| {
            if (seen.contains(u)) continue;
            seen.put(u, {}) catch @panic("out of memory");
            if (u != x and (u.op.isStorage() or rf.realize.contains(u))) {
                buffers.put(u, {}) catch @panic("out of memory");
                continue;
            }
            if (u.op == .reduce) reduces.append(g.alloc, u) catch @panic("out of memory");
            const data = if (u.op.isMovement() or u.op == .reduce) u.src[0..1] else u.src;
            for (data) |s| stack.append(g.alloc, s) catch @panic("out of memory");
        }
        if (buffers.count() > 3) return true;
        // a reduce that reads a buffer is a whole loop: don't redo it per element
        for (reduces.items) |r| {
            for (toposort(g, r, false)) |u| {
                if (u != x and (u.op.isStorage() or rf.realize.contains(u))) return true;
            }
        }
        return false;
    }

    /// Un-realize every buffer keepBuffer() doesn't want, producers first, so
    /// each value is judged on the buffers that are really left below it.
    fn removeCheapBuffers(rf: *Rangeify, outputs: []const *const UOp) void {
        const sink = rf.g.sink(outputs) catch unreachable;
        for (toposort(rf.g, sink, false)) |x| {
            if (!rf.realize.contains(x)) continue;
            const is_output = std.mem.indexOfScalar(*const UOp, outputs, x) != null;
            if (!is_output and !keepBuffer(rf, x)) _ = rf.realize.orderedRemove(x);
        }
    }

    /// The UOps of ONE kernel, srcs first. An AFTER is where another kernel's
    /// work begins: we take its buffer and stop, without walking into the
    /// kernel that wrote it.
    fn kernelNodes(g: *Graph, u: *const UOp, seen: *std.AutoHashMap(*const UOp, void), out: *std.ArrayList(*const UOp)) void {
        if (seen.contains(u)) return;
        seen.put(u, {}) catch @panic("out of memory");
        const srcs = if (u.op == .after) u.src[0..1] else u.src;
        for (srcs) |s| kernelNodes(g, s, seen, out);
        out.append(g.alloc, u) catch @panic("out of memory");
    }

    /// A kernel (an END, or a STORE with no loop) as a CALL of a reusable body.
    fn toCall(g: *Graph, kernel: *const UOp) Error!*const UOp {
        var map = Subst.init(g.alloc);
        var args: std.ArrayList(*const UOp) = .empty;
        var slot_of = std.AutoHashMap(*const UOp, u32).init(g.alloc); // buffer -> PARAM slot
        var ranges: u32 = 0;
        var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
        var nodes: std.ArrayList(*const UOp) = .empty;
        kernelNodes(g, kernel, &seen, &nodes);
        for (nodes.items) |u| {
            switch (u.op) {
                .buffer, .@"extern", .alloc => {
                    if (slot_of.contains(u)) continue;
                    const slot: u32 = @intCast(args.items.len);
                    slot_of.put(u, slot) catch @panic("out of memory");
                    args.append(g.alloc, u) catch @panic("out of memory");
                    const size: ?usize = if (u.shape.len == 0) null else u.shape[0];
                    map.put(u, g.param(slot, u.arg.param.dtype, size)) catch @panic("out of memory");
                },
                .after => {
                    // a buffer some kernel writes first: the CALL waits on the AFTER
                    const buf = u.src[0];
                    const slot = slot_of.get(buf).?; // its BUFFER came first, in toposort order
                    args.items[slot] = u;
                    map.put(u, map.get(buf).?) catch @panic("out of memory");
                },
                .range => {
                    map.put(u, g.range(@intCast(u.src[0].intValue().?), ranges)) catch @panic("out of memory");
                    ranges += 1;
                },
                else => {},
            }
        }
        const body = try g.sink(&.{try substitute(g, kernel, &map)});
        return g.call(body, args.items);
    }

    /// The whole scheduler: rangeify (192), drop cheap buffers, write the
    /// kernels (193), and make them CALLs, in the order they must run.
    fn schedule(g: *Graph, outputs: []const *const UOp) Error!struct { calls: []const *const UOp, lower: Lower } {
        const rf = g.alloc.create(Rangeify) catch @panic("out of memory");
        rf.* = Rangeify.init(g);
        const sink = try g.sink(outputs);
        try rf.walk(sink);
        removeCheapBuffers(rf, outputs);
        var lw = Lower.init(g, rf);
        _ = try lw.run(sink);
        const calls = g.alloc.alloc(*const UOp, lw.kernels.items.len) catch @panic("out of memory");
        for (lw.kernels.items, calls) |k, *c| c.* = try toCall(g, k);
        return .{ .calls = calls, .lower = lw };
    }
    const CRender = struct {
        g: *Graph,
        w: *std.Io.Writer,
        accs: std.AutoHashMap(*const UOp, usize),
        depth: usize = 1,

        fn ctype(d: DType) []const u8 {
            return switch (commit(d)) {
                .f32 => "float",
                .i32, .bool => "int",
                else => "void",
            };
        }

        fn indent(r: *CRender) std.Io.Writer.Error!void {
            for (0..r.depth) |_| try r.w.writeAll("  ");
        }

        fn expr(r: *CRender, u: *const UOp) std.Io.Writer.Error!void {
            const w = r.w;
            switch (u.op) {
                .constant => switch (u.arg) {
                    .int => |v| try w.print("{d}", .{v}),
                    .boolean => |v| try w.writeAll(if (v) "1" else "0"),
                    .float => |v| {
                        if (std.math.isNan(v)) return w.writeAll("__builtin_nanf(\"\")");
                        if (std.math.isInf(v)) return w.writeAll(if (v > 0) "__builtin_inff()" else "-__builtin_inff()");
                        // huge or tiny numbers in scientific notation: 1e30
                        // written out is 31 digits, too many for C's floats
                        var buf: [64]u8 = undefined;
                        const big_or_tiny = v != 0 and (@abs(v) >= 1e15 or @abs(v) < 1e-6);
                        const digits = (if (big_or_tiny) std.fmt.bufPrint(&buf, "{e}", .{v}) else std.fmt.bufPrint(&buf, "{d}", .{v})) catch unreachable;
                        try w.print("{s}{s}f", .{ digits, if (std.mem.indexOfAny(u8, digits, ".e") == null) ".0" else "" });
                    },
                    else => unreachable,
                },
                .range => try w.print("r{d}", .{u.arg.int}),
                .param => try w.print("p{d}[0]", .{u.arg.param.slot}), // a scalar buffer
                .index => {
                    if (reduceLane(u)) |rl| return w.print("acc{d}[{d}]", .{ r.accs.get(rl.red).?, rl.lane });
                    try w.print("p{d}[", .{u.src[0].arg.param.slot});
                    try r.expr(u.src[1]);
                    try w.writeAll("]");
                },
                .reduce => try w.print("acc{d}", .{r.accs.get(u).?}),
                .where => {
                    try w.writeAll("(");
                    try r.expr(u.src[0]);
                    try w.writeAll(" ? ");
                    try r.expr(u.src[1]);
                    try w.writeAll(" : ");
                    try r.expr(u.src[2]);
                    try w.writeAll(")");
                },
                .cast => {
                    // to bool is x != 0 (183), not C's (int)x
                    if (u.dtype == .bool) try w.writeAll("(") else try w.print("(({s})", .{ctype(u.dtype)});
                    try r.expr(u.src[0]);
                    try w.writeAll(if (u.dtype == .bool) " != 0)" else ")");
                },
                .bitcast => {
                    // the same 32 bits: a memcpy, which C compilers turn into a
                    // plain register move. (*(int *)&x would break C's aliasing rules.)
                    if (commit(u.src[0].dtype) == u.dtype) return r.expr(u.src[0]);
                    try w.writeAll(if (u.dtype == .f32) "i2f(" else "f2i(");
                    try r.expr(u.src[0]);
                    try w.writeAll(")");
                },
                .recip => {
                    try w.writeAll("(1.0f / ");
                    try r.expr(u.src[0]);
                    try w.writeAll(")");
                },
                .max, .div, .mod => {
                    const name = switch (u.op) {
                        .max => if (u.dtype.isFloat()) "fmax2" else "imax2",
                        .div => "idiv",
                        else => "imod",
                    };
                    try w.print("{s}(", .{name});
                    try r.expr(u.src[0]);
                    try w.writeAll(", ");
                    try r.expr(u.src[1]);
                    try w.writeAll(")");
                },
                .add, .mul, .xor, .shl, .cmplt, .cmpne => {
                    const sym = switch (u.op) {
                        .add => if (u.dtype == .bool) " | " else " + ", // bool ADD is OR (183)
                        .mul => " * ",
                        .xor => " ^ ",
                        .shl => " << ",
                        .cmplt => " < ",
                        else => " != ",
                    };
                    try w.writeAll("(");
                    try r.expr(u.src[0]);
                    try w.writeAll(sym);
                    try r.expr(u.src[1]);
                    try w.writeAll(")");
                },
                else => unreachable,
            }
        }

        fn openLoop(r: *CRender, rng: *const UOp) std.Io.Writer.Error!void {
            try r.indent();
            try r.w.print("for (int r{d} = 0; r{d} < {d}; r{d}++) {{\n", .{ rng.arg.int, rng.arg.int, rng.src[0].intValue().?, rng.arg.int });
            r.depth += 1;
        }

        fn closeLoop(r: *CRender) std.Io.Writer.Error!void {
            r.depth -= 1;
            try r.indent();
            try r.w.writeAll("}\n");
        }

        /// Emit, as statements, every REDUCE that `u` uses (but not those
        /// inside them: each reduce emits its own).
        fn hoistReduces(r: *CRender, u: *const UOp) std.Io.Writer.Error!void {
            if (u.op == .reduce) {
                if (!r.accs.contains(u)) try r.reduceStmt(u);
                return;
            }
            for (u.src) |s| try r.hoistReduces(s);
        }

        fn reduceStmt(r: *CRender, red: *const UOp) std.Io.Writer.Error!void {
            const n = r.accs.count();
            // claim the name now: a reduce inside this one, emitted below,
            // must not get the same accumulator
            r.accs.put(red, n) catch @panic("out of memory");
            const op = red.arg.reduce.op;
            // a vector reduce (197) has one accumulator per lane: an array
            const lanes = vectorLanes(r.g, red.src[0]);
            const vector = red.src[0].op == .stack;
            try r.indent();
            if (vector) {
                try r.w.print("{s} acc{d}[{d}] = {{", .{ ctype(red.dtype), n, lanes.len });
                for (lanes, 0..) |_, l| {
                    if (l > 0) try r.w.writeAll(", ");
                    try r.expr(identityConst(r.g, op, red.dtype));
                }
                try r.w.writeAll("};\n");
            } else {
                try r.w.print("{s} acc{d} = ", .{ ctype(red.dtype), n });
                try r.expr(identityConst(r.g, op, red.dtype));
                try r.w.writeAll(";\n");
            }
            for (red.src[1..]) |rng| try r.openLoop(rng);
            try r.hoistReduces(red.src[0]); // a reduce inside goes inside our loops
            for (lanes, 0..) |lane, l| {
                var name_buf: [32]u8 = undefined;
                const name = if (vector)
                    std.fmt.bufPrint(&name_buf, "acc{d}[{d}]", .{ n, l }) catch unreachable
                else
                    std.fmt.bufPrint(&name_buf, "acc{d}", .{n}) catch unreachable;
                try r.indent();
                switch (op) {
                    .max => try r.w.print("{s} = {s}({s}, ", .{ name, if (red.dtype.isFloat()) "fmax2" else "imax2", name }),
                    else => try r.w.print("{s} = {s} {s} ", .{ name, name, if (op == .add) "+" else "*" }),
                }
                try r.expr(lane);
                try r.w.writeAll(if (op == .max) ");\n" else ";\n");
            }
            for (red.src[1..]) |_| try r.closeLoop();
        }

        fn stmt(r: *CRender, u: *const UOp) std.Io.Writer.Error!void {
            switch (u.op) {
                .end => {
                    for (u.src[1..]) |rng| try r.openLoop(rng);
                    try r.stmt(u.src[0]);
                    for (u.src[1..]) |_| try r.closeLoop();
                },
                .store => {
                    try r.hoistReduces(u.src[1]);
                    try r.indent();
                    try r.expr(u.src[0]);
                    try r.w.writeAll(" = ");
                    try r.expr(u.src[1]);
                    try r.w.writeAll(";\n");
                },
                .sink => for (u.src) |s| try r.stmt(s),
                else => unreachable,
            }
        }
    };

    /// The lanes of a vector: a STACK (of STACKs...) flattened, row-major.
    fn vectorLanes(g: *Graph, u: *const UOp) []const *const UOp {
        if (u.op != .stack) return g.alloc.dupe(*const UOp, &.{u}) catch @panic("out of memory");
        var out: std.ArrayList(*const UOp) = .empty;
        for (u.src) |s| out.appendSlice(g.alloc, vectorLanes(g, s)) catch @panic("out of memory");
        return out.items;
    }

    /// INDEX(INDEX(REDUCE, a), b) with constant a, b: which reduce, which lane.
    fn reduceLane(u: *const UOp) ?struct { red: *const UOp, lane: usize } {
        var x = u;
        var idx: [8]usize = undefined;
        var k: usize = 0;
        while (x.op == .index) {
            if (x.src.len != 2) return null;
            const c = x.src[1].intValue() orelse return null;
            idx[k] = @intCast(c);
            k += 1;
            x = x.src[0];
        }
        if (x.op != .reduce or k == 0) return null;
        // the outermost INDEX was found first: reverse into axis order
        std.mem.reverse(usize, idx[0..k]);
        var lane: usize = 0;
        for (idx[0..k], x.shape[0..k]) |i, n| lane = lane * n + i;
        return .{ .red = x, .lane = lane };
    }

    const c_helpers =
        \\static inline int idiv(int a, int b) { int q = a / b; return (q * b != a && ((a < 0) != (b < 0))) ? q - 1 : q; }
        \\static inline int imod(int a, int b) { return a - idiv(a, b) * b; }
        \\static inline float fmax2(float a, float b) { return a > b ? a : b; }
        \\static inline int imax2(int a, int b) { return a > b ? a : b; }
        \\static inline int f2i(float x) { int i; __builtin_memcpy(&i, &x, 4); return i; }
        \\static inline float i2f(int i) { float x; __builtin_memcpy(&x, &i, 4); return x; }
        \\
    ;

    /// A kernel's body (a CALL's src[0]) as one C function: void kernel(void **b).
    fn renderC(g: *Graph, body: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var params: [16]?*const UOp = @splat(null);
        var n: usize = 0;
        for (toposort(g, body, false)) |u| {
            if (u.op != .param) continue;
            params[u.arg.param.slot] = u;
            n = @max(n, u.arg.param.slot + 1);
        }
        try w.writeAll(c_helpers);
        try w.writeAll("void kernel(void **b) {\n");
        for (params[0..n], 0..) |p, i| {
            const ty = CRender.ctype(p.?.arg.param.dtype);
            try w.print("  {s} *p{d} = ({s} *)b[{d}];\n", .{ ty, i, ty, i });
        }
        var r: CRender = .{ .g = g, .w = w, .accs = .init(g.alloc) };
        try r.stmt(body);
        try w.writeAll("}\n");
    }
    /// The loops each node is inside: its open ranges (188's openRanges).
    fn loopsOf(it: *Interp, u: *const UOp) usize {
        return it.openRanges(u).len;
    }

    /// Every REDUCE as an accumulator: ALLOC, STORE identity, a loop of
    /// STORE(acc, LOAD(acc) op x), then LOAD after the loop. Also returns the
    /// ordering edges for the linearizer: a reduce's RANGE comes after its
    /// accumulator is set up.
    fn lowerReduces(g: *Graph, ast: *const UOp, edges: *std.AutoHashMap(*const UOp, *const UOp)) Error!*const UOp {
        var map = Subst.init(g.alloc);
        var slot: u32 = 200;
        var it = Interp.init(g);
        for (toposort(g, ast, false)) |red| {
            if (red.op != .reduce) continue;
            const loops = red.src[1..];
            const x = try substitute(g, red.src[0], &map);
            const acc = g.local(slot, commit(red.dtype), null);
            slot += 1;
            // set it up inside whatever loops the reduce itself is inside
            const outer = it.openRanges(red);
            const init = try g.store(try g.after(acc, outer), identityConst(g, red.arg.reduce.op, red.dtype));
            const inside = try g.after(acc, std.mem.concat(g.alloc, *const UOp, &.{ &.{init}, loops }) catch @panic("out of memory"));
            const step = try g.store(inside, try g.alu(red.arg.reduce.op, &.{ try g.load(inside), x }));
            const done = try g.end(step, loops);
            map.put(red, try g.load(try g.after(acc, &.{done}))) catch @panic("out of memory");
            for (loops) |r| edges.put(r, init) catch @panic("out of memory");
        }
        return substitute(g, ast, &map);
    }

    const Priority = struct { loops: usize, priority: i32, slot: i64 };

    fn priority(it: *Interp, u: *const UOp) Priority {
        const p: i32 = switch (u.op) {
            .param => -20,
            .alloc => -18,
            .load => -1, // loads early
            .store => 1, //                 stores late
            .range => 5,
            .end => -5,
            else => 0,
        };
        const slot: i64 = if (u.op == .param) u.arg.param.slot else 0;
        return .{ .loops = loopsOf(it, u), .priority = p, .slot = slot };
    }

    fn keyLess(a: Priority, b: Priority) bool {
        if (a.loops != b.loops) return a.loops < b.loops;
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.slot < b.slot;
    }

    /// The kernel as a flat list, close to the ideal order. (tinygrad: linearize)
    fn linearize(g: *Graph, sink: *const UOp, edges: *const std.AutoHashMap(*const UOp, *const UOp)) []const *const UOp {
        var it = Interp.init(g);
        const all = toposort(g, sink, false);
        // the deps of each node: its srcs, plus the ordering edges
        var deps = std.AutoHashMap(*const UOp, []const *const UOp).init(g.alloc);
        var users = std.AutoHashMap(*const UOp, usize).init(g.alloc);
        for (all) |u| {
            var d: std.ArrayList(*const UOp) = .empty;
            d.appendSlice(g.alloc, u.src) catch @panic("out of memory");
            if (edges.get(u)) |e| d.append(g.alloc, e) catch @panic("out of memory");
            deps.put(u, d.items) catch @panic("out of memory");
            for (d.items) |s| {
                const gop = users.getOrPut(s) catch @panic("out of memory");
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }
        // the ideal order: sorted by key
        const ideal = g.alloc.dupe(*const UOp, all) catch @panic("out of memory");
        std.mem.sort(*const UOp, ideal, &it, struct {
            fn lt(ctx: *Interp, a: *const UOp, b: *const UOp) bool {
                return keyLess(priority(ctx, a), priority(ctx, b));
            }
        }.lt);
        var order = std.AutoHashMap(*const UOp, usize).init(g.alloc);
        for (ideal, 0..) |u, i| order.put(u, i) catch @panic("out of memory");
        // walk back from the sink: of the ready nodes, place the latest in the ideal order
        var ready: std.ArrayList(*const UOp) = .empty;
        ready.append(g.alloc, sink) catch @panic("out of memory");
        var out: std.ArrayList(*const UOp) = .empty;
        while (ready.items.len > 0) {
            var best: usize = 0;
            for (ready.items, 0..) |u, i| {
                if (order.get(u).? > order.get(ready.items[best]).?) best = i;
            }
            const u = ready.swapRemove(best);
            out.append(g.alloc, u) catch @panic("out of memory");
            for (deps.get(u).?) |s| {
                const left = users.getPtr(s).?;
                left.* -= 1;
                if (left.* == 0) ready.append(g.alloc, s) catch @panic("out of memory");
            }
        }
        std.mem.reverse(*const UOp, out.items);
        return out.items;
    }

    /// The list as C, one line per UOp. Literals, ranges and addresses are
    /// written in place; everything else gets a name.
    fn renderLinear(g: *Graph, list: []const *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var names = std.AutoHashMap(*const UOp, []const u8).init(g.alloc);
        try w.writeAll(c_helpers);
        try w.writeAll("void kernel(void **b) {\n");
        var depth: usize = 1;
        for (list, 0..) |u, n| {
            const name: []const u8 = switch (u.op) {
                .param, .alloc => blk: {
                    const slot = u.arg.param.slot;
                    const ty = CRender.ctype(u.arg.param.dtype);
                    const nm = std.fmt.allocPrint(g.alloc, "{s}{d}", .{ if (u.op == .param) "p" else "a", slot }) catch @panic("out of memory");
                    for (0..depth) |_| try w.writeAll("  ");
                    if (u.op == .param) {
                        try w.print("{s} *{s} = ({s} *)b[{d}];\n", .{ ty, nm, ty, slot });
                    } else try w.print("{s} {s}[{d}];\n", .{ ty, nm, @max(prod(u.shape), 1) });
                    break :blk nm;
                },
                .constant => blk: {
                    var buf: std.Io.Writer.Allocating = .init(g.alloc);
                    var r: CRender = .{ .g = g, .w = &buf.writer, .accs = .init(g.alloc) };
                    try r.expr(u);
                    break :blk buf.written();
                },
                .range => blk: {
                    for (0..depth) |_| try w.writeAll("  ");
                    try w.print("for (int r{d} = 0; r{d} < {d}; r{d}++) {{\n", .{ u.arg.int, u.arg.int, u.src[0].intValue().?, u.arg.int });
                    depth += 1;
                    break :blk std.fmt.allocPrint(g.alloc, "r{d}", .{u.arg.int}) catch @panic("out of memory");
                },
                .end => blk: {
                    for (u.src[1..]) |_| {
                        depth -= 1;
                        for (0..depth) |_| try w.writeAll("  ");
                        try w.writeAll("}\n");
                    }
                    break :blk "";
                },
                .after => names.get(u.src[0]).?, // the same memory, later
                .stack => "", // only ever a buffer's shape here
                .index => std.fmt.allocPrint(g.alloc, "{s}[{s}]", .{ names.get(u.src[0]).?, names.get(u.src[1]).? }) catch @panic("out of memory"),
                .sink => "",
                .store => blk: {
                    const target = names.get(u.src[0]).?;
                    const addr = if (u.src[0].op == .index) target else std.fmt.allocPrint(g.alloc, "{s}[0]", .{target}) catch @panic("out of memory");
                    for (0..depth) |_| try w.writeAll("  ");
                    try w.print("{s} = {s};\n", .{ addr, names.get(u.src[1]).? });
                    break :blk "";
                },
                else => blk: {
                    // a value: load, ALU op, ...
                    const nm = std.fmt.allocPrint(g.alloc, "v{d}", .{n}) catch @panic("out of memory");
                    for (0..depth) |_| try w.writeAll("  ");
                    try w.print("{s} {s} = ", .{ CRender.ctype(u.dtype), nm });
                    switch (u.op) {
                        .load => {
                            const src = names.get(u.src[0]).?;
                            if (u.src[0].op == .index) try w.writeAll(src) else try w.print("{s}[0]", .{src});
                        },
                        .where => try w.print("({s} ? {s} : {s})", .{ names.get(u.src[0]).?, names.get(u.src[1]).?, names.get(u.src[2]).? }),
                        .cast => if (u.dtype == .bool)
                            try w.print("({s} != 0)", .{names.get(u.src[0]).?})
                        else
                            try w.print("(({s}){s})", .{ CRender.ctype(u.dtype), names.get(u.src[0]).? }),
                        .recip => try w.print("(1.0f / {s})", .{names.get(u.src[0]).?}),
                        .max => try w.print("{s}({s}, {s})", .{ if (u.dtype.isFloat()) "fmax2" else "imax2", names.get(u.src[0]).?, names.get(u.src[1]).? }),
                        .div, .mod => try w.print("{s}({s}, {s})", .{ if (u.op == .div) "idiv" else "imod", names.get(u.src[0]).?, names.get(u.src[1]).? }),
                        else => {
                            const sym = switch (u.op) {
                                .add => if (u.dtype == .bool) "|" else "+",
                                .mul => "*",
                                .xor => "^",
                                .shl => "<<",
                                .cmplt => "<",
                                .cmpne => "!=",
                                else => unreachable,
                            };
                            try w.print("({s} {s} {s})", .{ names.get(u.src[0]).?, sym, names.get(u.src[1]).? });
                        },
                    }
                    try w.writeAll(";\n");
                    break :blk nm;
                },
            };
            names.put(u, name) catch @panic("out of memory");
        }
        try w.writeAll("}\n");
    }
};

const arm = struct {
    const CTok = enum { ident, keyword, num, str, punct, eof };

    const CToken = struct {
        kind: CTok,
        /// The characters of the token, a slice of the source.
        text: []const u8,
        /// For a num: its value.
        num: u32 = 0,
        /// Which line it is on, counting from 1: for error messages.
        line: u32,

        fn is(tok: CToken, kind: CTok, text: []const u8) bool {
            return tok.kind == kind and std.mem.eql(u8, tok.text, text);
        }
    };

    const c_keywords = [_][]const u8{ "int", "char", "void", "if", "else", "while", "for", "return", "break", "continue", "extern" };

    /// Punctuation, longest first: the first one that matches is the longest
    /// that does.
    const c_puncts = [_][]const u8{
        "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "++", "--", "+=", "-=",
        "+",  "-",  "*",  "/",  "%",  "&",  "|",  "^",  "~",  "!",  "<",  ">",
        "=",  "(",  ")",  "{",  "}",  "[",  "]",  ";",  ",",
    };

    fn isNameChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_';
    }

    /// What the character after a backslash stands for.
    fn cEscape(c: u8) !u8 {
        return switch (c) {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            '0' => 0,
            '\\', '\'', '"' => c,
            else => error.BadEscape,
        };
    }

    /// The tokens of `source`, ending with an eof token. Their text points
    /// into `source`. The caller frees the slice.
    fn cLex(alloc: std.mem.Allocator, source: []const u8) ![]CToken {
        var toks: std.ArrayList(CToken) = .empty;
        errdefer toks.deinit(alloc);
        var line: u32 = 1;
        var i: usize = 0;
        while (i < source.len) {
            const c = source[i];
            const start = i;
            if (c == '\n') {
                line += 1;
                i += 1;
            } else if (c == ' ' or c == '\t' or c == '\r') {
                i += 1;
            } else if (std.mem.startsWith(u8, source[i..], "//")) {
                // a comment to the end of the line: stop AT the newline, so
                // that the branch above still counts it
                while (i < source.len and source[i] != '\n') i += 1;
            } else if (std.mem.startsWith(u8, source[i..], "/*")) {
                // a comment to the next */, which may be lines away
                const end = std.mem.indexOfPos(u8, source, i + 2, "*/") orelse return error.UnterminatedComment;
                line += @intCast(std.mem.count(u8, source[i..end], "\n"));
                i = end + 2;
            } else if (std.ascii.isDigit(c)) {
                // A number runs on while there are name characters (so 0x1f
                // is one token, and so is the mistake 12ab). Decimal, or
                // hexadecimal after 0x. (C reads 017 as octal, 15: we refuse
                // a leading 0 instead of quietly reading it as 17. Zig's 0b,
                // 0o and 1_000 aren't C either.)
                while (i < source.len and isNameChar(source[i])) i += 1;
                const text = source[start..i];
                const hex = std.mem.startsWith(u8, text, "0x") or std.mem.startsWith(u8, text, "0X");
                if (!hex and (text.len > 1 and text[0] == '0')) return error.BadNumber;
                if (std.mem.indexOfScalar(u8, text, '_') != null) return error.BadNumber;
                const value = std.fmt.parseInt(u32, if (hex) text[2..] else text, if (hex) 16 else 10) catch return error.BadNumber;
                try toks.append(alloc, .{ .kind = .num, .text = source[start..i], .num = value, .line = line });
            } else if (isNameChar(c)) {
                while (i < source.len and isNameChar(source[i])) i += 1;
                const text = source[start..i];
                var kind: CTok = .ident;
                for (c_keywords) |kw| {
                    // the WHOLE name must be the keyword: `interest` is not `int`
                    if (std.mem.eql(u8, text, kw)) kind = .keyword;
                }
                try toks.append(alloc, .{ .kind = kind, .text = text, .line = line });
            } else if (c == '\'') {
                // 'a' or '\n': a number
                if (i + 2 >= source.len) return error.BadCharacter;
                var value: u8 = source[i + 1];
                i += 2;
                if (value == '\\') {
                    value = try cEscape(source[i]);
                    i += 1;
                }
                if (i >= source.len or source[i] != '\'') return error.BadCharacter;
                i += 1;
                try toks.append(alloc, .{ .kind = .num, .text = source[start..i], .num = value, .line = line });
            } else if (c == '"') {
                // Up to the closing quote. A backslash protects the character
                // after it, so that \" doesn't end the string.
                i += 1;
                while (i < source.len and source[i] != '"') {
                    if (source[i] == '\n') return error.UnterminatedString;
                    // an escape must be one we know (the same as for 'a'),
                    // and the assembler (216) knows the same ones, except \'
                    if (source[i] == '\\' and i + 1 < source.len) {
                        if (source[i + 1] == '\n') return error.UnterminatedString;
                        _ = try cEscape(source[i + 1]);
                        if (source[i + 1] == '\'') return error.BadEscape;
                    }
                    i += if (source[i] == '\\') 2 else 1;
                }
                if (i >= source.len) return error.UnterminatedString;
                i += 1;
                try toks.append(alloc, .{ .kind = .str, .text = source[start + 1 .. i - 1], .line = line });
            } else {
                const found = for (c_puncts) |p| {
                    if (std.mem.startsWith(u8, source[i..], p)) break p;
                } else return error.BadCharacter;
                i += found.len;
                try toks.append(alloc, .{ .kind = .punct, .text = source[start..i], .line = line });
            }
        }
        try toks.append(alloc, .{ .kind = .eof, .text = "", .line = line });
        return toks.toOwnedSlice(alloc);
    }
    const CType = union(enum) {
        int,
        char,
        void,
        ptr: *const CType,
        array: struct { elem: *const CType, len: u32 },
    };

    const CUnary = enum { neg, not, lnot };

    const CBinary = enum { mul, div, mod, add, sub, shl, shr, lt, le, gt, ge, eq, ne, bit_and, bit_xor, bit_or, log_and, log_or };

    const CExpr = union(enum) {
        num: u32,
        /// The text between the quotes, escapes and all.
        str: []const u8,
        /// A variable of the function: its number in the function's list.
        local: u32,
        /// Any other name: a global variable, or a function.
        global: []const u8,
        unary: struct { op: CUnary, arg: *CExpr },
        /// *p. `byte` is for 228: read one byte there, and not a word.
        deref: struct { arg: *CExpr, byte: bool = false },
        /// &x
        addr: *CExpr,
        binary: struct { op: CBinary, lhs: *CExpr, rhs: *CExpr },
        assign: struct { target: *CExpr, value: *CExpr },
        call: struct { name: []const u8, args: []*CExpr },
        /// a[i]
        index: struct { base: *CExpr, at: *CExpr },
        cast: struct { to: CType, arg: *CExpr },
    };

    const CVar = struct { name: []const u8, type: CType };

    const CBinaryInfo = struct { text: []const u8, op: CBinary, strength: u8 };

    /// The binary operators, weakest first. Equal strength: same line in C's
    /// precedence table.
    const c_binary_ops = [_]CBinaryInfo{
        .{ .text = "||", .op = .log_or, .strength = 1 },
        .{ .text = "&&", .op = .log_and, .strength = 2 },
        .{ .text = "|", .op = .bit_or, .strength = 3 },
        .{ .text = "^", .op = .bit_xor, .strength = 4 },
        .{ .text = "&", .op = .bit_and, .strength = 5 },
        .{ .text = "==", .op = .eq, .strength = 6 },
        .{ .text = "!=", .op = .ne, .strength = 6 },
        .{ .text = "<", .op = .lt, .strength = 7 },
        .{ .text = "<=", .op = .le, .strength = 7 },
        .{ .text = ">", .op = .gt, .strength = 7 },
        .{ .text = ">=", .op = .ge, .strength = 7 },
        .{ .text = "<<", .op = .shl, .strength = 8 },
        .{ .text = ">>", .op = .shr, .strength = 8 },
        .{ .text = "+", .op = .add, .strength = 9 },
        .{ .text = "-", .op = .sub, .strength = 9 },
        .{ .text = "*", .op = .mul, .strength = 10 },
        .{ .text = "/", .op = .div, .strength = 10 },
        .{ .text = "%", .op = .mod, .strength = 10 },
    };

    const CParser = struct {
        toks: []const CToken,
        at: usize = 0,
        /// Every node of the tree is allocated here. Use an arena, and free
        /// the whole tree at once.
        alloc: std.mem.Allocator,
        /// The variables of the function being parsed (226).
        locals: std.ArrayList(CVar) = .empty,
        /// The variables whose names can be seen right now, as numbers in
        /// `locals`. The ones declared last are at the end.
        scope: std.ArrayList(u32) = .empty,
        /// Where in `scope` the block being parsed began (226).
        block_start: usize = 0,

        fn peek(p: *const CParser) CToken {
            return p.toks[p.at];
        }

        fn next(p: *CParser) CToken {
            const tok = p.toks[p.at];
            if (tok.kind != .eof) p.at += 1;
            return tok;
        }

        /// Is the next token this punctuation or keyword?
        fn sees(p: *const CParser, text: []const u8) bool {
            const tok = p.peek();
            return (tok.kind == .punct or tok.kind == .keyword) and std.mem.eql(u8, tok.text, text);
        }

        /// Takes the next token if it is this punctuation or keyword.
        fn eat(p: *CParser, text: []const u8) bool {
            if (!p.sees(text)) return false;
            p.at += 1;
            return true;
        }

        fn expect(p: *CParser, text: []const u8) !void {
            if (!p.eat(text)) return error.SyntaxError;
        }

        /// After an error: the line of the token the parser stopped at.
        fn line(p: *const CParser) u32 {
            return p.peek().line;
        }

        fn new(p: *CParser, e: CExpr) !*CExpr {
            const node = try p.alloc.create(CExpr);
            node.* = e;
            return node;
        }

        /// A copy of a whole tree. The sugar needs it: in a = a + b the two
        /// `a`s must be two trees, because 228 will rewrite trees in place.
        fn clone(p: *CParser, e: *const CExpr) !*CExpr {
            return p.new(switch (e.*) {
                .num, .str, .local, .global => e.*,
                .unary => |u| .{ .unary = .{ .op = u.op, .arg = try p.clone(u.arg) } },
                .deref => |d| .{ .deref = .{ .arg = try p.clone(d.arg), .byte = d.byte } },
                .addr => |a| .{ .addr = try p.clone(a) },
                .binary => |b| .{ .binary = .{ .op = b.op, .lhs = try p.clone(b.lhs), .rhs = try p.clone(b.rhs) } },
                .assign => |a| .{ .assign = .{ .target = try p.clone(a.target), .value = try p.clone(a.value) } },
                .call => |c| blk: {
                    const args = try p.alloc.alloc(*CExpr, c.args.len);
                    for (args, c.args) |*to, from| to.* = try p.clone(from);
                    break :blk .{ .call = .{ .name = c.name, .args = args } };
                },
                .index => |x| .{ .index = .{ .base = try p.clone(x.base), .at = try p.clone(x.at) } },
                .cast => |c| .{ .cast = .{ .to = c.to, .arg = try p.clone(c.arg) } },
            });
        }

        /// The local variable with this name that can be seen from here. If
        /// two can (an inner block declared the name again), the one declared
        /// LAST wins: so look from the end of `scope`.
        fn lookup(p: *const CParser, name: []const u8) ?u32 {
            var i = p.scope.items.len;
            while (i > 0) {
                i -= 1;
                const n = p.scope.items[i];
                if (std.mem.eql(u8, p.locals.items[n].name, name)) return n;
            }
            return null;
        }

        /// `int`, `char` or `void`, if one is next.
        fn parseBaseType(p: *CParser) ?CType {
            if (p.eat("int")) return .int;
            if (p.eat("char")) return .char;
            if (p.eat("void")) return .void;
            return null;
        }

        /// Any number of `*`: each makes a pointer to the type so far.
        fn parsePointers(p: *CParser, base: CType) !CType {
            var t = base;
            while (p.eat("*")) {
                const pointee = try p.alloc.create(CType);
                pointee.* = t;
                t = .{ .ptr = pointee };
            }
            return t;
        }

        fn startsType(tok: CToken) bool {
            return tok.is(.keyword, "int") or tok.is(.keyword, "char") or tok.is(.keyword, "void");
        }

        fn parsePrimary(p: *CParser) anyerror!*CExpr {
            const tok = p.next();
            switch (tok.kind) {
                .num => return p.new(.{ .num = tok.num }),
                .str => return p.new(.{ .str = tok.text }),
                .ident => {
                    if (p.eat("(")) {
                        // a call: expressions with commas between, up to the )
                        var args: std.ArrayList(*CExpr) = .empty;
                        if (!p.eat(")")) {
                            while (true) {
                                try args.append(p.alloc, try p.parseExpr());
                                if (!p.eat(",")) break;
                            }
                            try p.expect(")");
                        }
                        return p.new(.{ .call = .{ .name = tok.text, .args = args.items } });
                    }
                    if (p.lookup(tok.text)) |n| return p.new(.{ .local = n });
                    return p.new(.{ .global = tok.text });
                },
                else => {},
            }
            if (tok.is(.punct, "(")) {
                // brackets leave no node: they only decided the tree's shape
                const inside = try p.parseExpr();
                try p.expect(")");
                return inside;
            }
            p.at -= @intFromBool(tok.kind != .eof); // point the error at this token
            return error.SyntaxError;
        }

        /// e = e + 1 or e = e - 1: what ++ and -- mean.
        fn step(p: *CParser, target: *CExpr, op: CBinary) !*CExpr {
            try needTarget(target);
            const sum = try p.new(.{ .binary = .{ .op = op, .lhs = try p.clone(target), .rhs = try p.new(.{ .num = 1 }) } });
            return p.new(.{ .assign = .{ .target = target, .value = sum } });
        }

        fn parsePostfix(p: *CParser) anyerror!*CExpr {
            var e = try p.parsePrimary();
            while (true) {
                if (p.eat("[")) {
                    const at = try p.parseExpr();
                    try p.expect("]");
                    e = try p.new(.{ .index = .{ .base = e, .at = at } });
                } else if (p.eat("++")) {
                    // the stepped value, minus one again: the value from before
                    const stepped = try p.step(e, .add);
                    e = try p.new(.{ .binary = .{ .op = .sub, .lhs = stepped, .rhs = try p.new(.{ .num = 1 }) } });
                } else if (p.eat("--")) {
                    const stepped = try p.step(e, .sub);
                    e = try p.new(.{ .binary = .{ .op = .add, .lhs = stepped, .rhs = try p.new(.{ .num = 1 }) } });
                } else return e;
            }
        }

        fn parseUnary(p: *CParser) anyerror!*CExpr {
            // What follows a unary operator is again a unary: - - x, *p++, !*p.
            if (p.eat("-")) return p.new(.{ .unary = .{ .op = .neg, .arg = try p.parseUnary() } });
            if (p.eat("~")) return p.new(.{ .unary = .{ .op = .not, .arg = try p.parseUnary() } });
            if (p.eat("!")) return p.new(.{ .unary = .{ .op = .lnot, .arg = try p.parseUnary() } });
            if (p.eat("*")) return p.new(.{ .deref = .{ .arg = try p.parseUnary() } });
            if (p.eat("&")) {
                const arg = try p.parseUnary();
                try needTarget(arg); // only something that lives in memory has an address
                return p.new(.{ .addr = arg });
            }
            if (p.eat("++")) return p.step(try p.parseUnary(), .add);
            if (p.eat("--")) return p.step(try p.parseUnary(), .sub);
            if (p.sees("(") and startsType(p.toks[p.at + 1])) {
                // a cast: (type) in front of a unary
                p.at += 1;
                const to = try p.parsePointers(p.parseBaseType().?);
                try p.expect(")");
                return p.new(.{ .cast = .{ .to = to, .arg = try p.parseUnary() } });
            }
            return p.parsePostfix();
        }

        fn binaryInfo(tok: CToken) ?CBinaryInfo {
            if (tok.kind != .punct) return null;
            for (c_binary_ops) |info| {
                if (std.mem.eql(u8, tok.text, info.text)) return info;
            }
            return null;
        }

        /// Precedence climbing: a unary, then every operator that is at
        /// least `min` strong, each with its right-hand side.
        fn parseBinary(p: *CParser, min: u8) anyerror!*CExpr {
            var lhs = try p.parseUnary();
            while (binaryInfo(p.peek())) |info| {
                if (info.strength < min) break; // too weak: it belongs to someone above us
                p.at += 1;
                // the right-hand side takes only operators stronger than this one
                const rhs = try p.parseBinary(info.strength + 1);
                lhs = try p.new(.{ .binary = .{ .op = info.op, .lhs = lhs, .rhs = rhs } });
            }
            return lhs;
        }

        /// Only these can be assigned to, or have their address taken.
        fn needTarget(e: *const CExpr) !void {
            switch (e.*) {
                .local, .global, .deref, .index => {},
                else => return error.NotAssignable,
            }
        }

        fn parseAssign(p: *CParser) anyerror!*CExpr {
            const lhs = try p.parseBinary(1);
            if (p.eat("=")) {
                try needTarget(lhs);
                // a = b = c is a = (b = c)
                return p.new(.{ .assign = .{ .target = lhs, .value = try p.parseAssign() } });
            }
            for ([_]CBinaryInfo{ .{ .text = "+=", .op = .add, .strength = 0 }, .{ .text = "-=", .op = .sub, .strength = 0 } }) |sugar| {
                if (!p.eat(sugar.text)) continue;
                try needTarget(lhs);
                const sum = try p.new(.{ .binary = .{ .op = sugar.op, .lhs = try p.clone(lhs), .rhs = try p.parseAssign() } });
                return p.new(.{ .assign = .{ .target = lhs, .value = sum } });
            }
            return lhs;
        }

        fn parseExpr(p: *CParser) anyerror!*CExpr {
            return p.parseAssign();
        }
    };

    fn writeCType(w: *std.Io.Writer, t: CType) !void {
        switch (t) {
            .int, .char, .void => try w.writeAll(@tagName(t)),
            .ptr => |pointee| {
                try writeCType(w, pointee.*);
                try w.writeAll("*");
            },
            .array => |a| {
                try writeCType(w, a.elem.*);
                try w.print("[{d}]", .{a.len});
            },
        }
    }

    /// The tree as text: (operator operand operand). `locals` gives the
    /// local variables their names back.
    fn writeCExpr(w: *std.Io.Writer, e: *const CExpr, locals: []const CVar) !void {
        switch (e.*) {
            .num => |n| try w.print("{d}", .{n}),
            .str => |s| try w.print("\"{s}\"", .{s}),
            .local => |n| try w.writeAll(locals[n].name),
            .global => |name| try w.writeAll(name),
            .unary => |u| {
                try w.writeAll(switch (u.op) {
                    .neg => "(- ",
                    .not => "(~ ",
                    .lnot => "(! ",
                });
                try writeCExpr(w, u.arg, locals);
                try w.writeAll(")");
            },
            .deref => |d| {
                try w.writeAll(if (d.byte) "(*b " else "(* ");
                try writeCExpr(w, d.arg, locals);
                try w.writeAll(")");
            },
            .addr => |a| {
                try w.writeAll("(& ");
                try writeCExpr(w, a, locals);
                try w.writeAll(")");
            },
            .binary => |b| {
                const text = for (c_binary_ops) |info| {
                    if (info.op == b.op) break info.text;
                } else unreachable;
                try w.print("({s} ", .{text});
                try writeCExpr(w, b.lhs, locals);
                try w.writeAll(" ");
                try writeCExpr(w, b.rhs, locals);
                try w.writeAll(")");
            },
            .assign => |a| {
                try w.writeAll("(= ");
                try writeCExpr(w, a.target, locals);
                try w.writeAll(" ");
                try writeCExpr(w, a.value, locals);
                try w.writeAll(")");
            },
            .call => |c| {
                try w.print("(call {s}", .{c.name});
                for (c.args) |arg| {
                    try w.writeAll(" ");
                    try writeCExpr(w, arg, locals);
                }
                try w.writeAll(")");
            },
            .index => |x| {
                try w.writeAll("(index ");
                try writeCExpr(w, x.base, locals);
                try w.writeAll(" ");
                try writeCExpr(w, x.at, locals);
                try w.writeAll(")");
            },
            .cast => |c| {
                try w.writeAll("(cast ");
                try writeCType(w, c.to);
                try w.writeAll(" ");
                try writeCExpr(w, c.arg, locals);
                try w.writeAll(")");
            },
        }
    }
    /// How many bytes a value of this type takes. An int and a pointer are 4
    /// (one register), a char is 1, and an array is all its elements.
    fn cSizeOf(t: CType) u32 {
        return switch (t) {
            .int, .ptr => 4,
            .char => 1,
            .void => 0,
            .array => |a| a.len * cSizeOf(a.elem.*),
        };
    }

    const CStmt = union(enum) {
        expr: *CExpr,
        block: []*CStmt,
        @"if": struct { cond: *CExpr, then: *CStmt, otherwise: ?*CStmt },
        /// while and for. No condition: forever.
        loop: struct { cond: ?*CExpr, body: *CStmt, step: ?*CExpr },
        ret: ?*CExpr,
        brk,
        cont,
    };

    const CFunction = struct {
        name: []const u8,
        ret: CType,
        /// Every variable of the function. The first `params` of them are
        /// its parameters, in order.
        locals: []CVar,
        params: u32,
        body: *CStmt,
    };

    const CGlobal = struct {
        name: []const u8,
        type: CType,
        /// A number or a string, if any.
        init: ?*CExpr,
        /// Declared with `extern`: it lives in another file, and this one
        /// only needs to know its type.
        external: bool = false,
    };

    /// A function that is declared (`char *pick(int n);`) but not defined
    /// in this file.
    const CDeclared = struct { name: []const u8, ret: CType };

    /// One source file, parsed.
    const CUnit = struct { functions: []CFunction, globals: []CGlobal, declared: []CDeclared = &.{} };

    fn cNewStmt(p: *CParser, s: CStmt) !*CStmt {
        const node = try p.alloc.create(CStmt);
        node.* = s;
        return node;
    }

    /// After the base type: stars, a name, and maybe [length]. Empty
    /// brackets, as in `char s[]`, make a pointer: that is what an array
    /// parameter is.
    fn cParseDeclarator(p: *CParser, base: CType) !CVar {
        var t = try p.parsePointers(base);
        const name = p.next();
        if (name.kind != .ident) return error.SyntaxError;
        if (p.eat("[")) {
            const elem = try p.alloc.create(CType);
            elem.* = t;
            if (p.eat("]")) {
                t = .{ .ptr = elem };
            } else {
                const len = p.next();
                if (len.kind != .num) return error.SyntaxError;
                try p.expect("]");
                t = .{ .array = .{ .elem = elem, .len = len.num } };
            }
        }
        return .{ .name = name.text, .type = t };
    }

    /// Adds a variable to the function, visible from here on. Returns its
    /// number. The same name twice in one block is an error; in an inner
    /// block it is fine, and hides the outer one.
    fn cDeclare(p: *CParser, v: CVar) !u32 {
        for (p.scope.items[p.block_start..]) |n| {
            if (std.mem.eql(u8, p.locals.items[n].name, v.name)) return error.Redeclared;
        }
        const number: u32 = @intCast(p.locals.items.len);
        try p.locals.append(p.alloc, v);
        try p.scope.append(p.alloc, number);
        return number;
    }

    /// `int x = 1, *p, a[10];` with the base type already read. The
    /// variables are declared, and what is left for the tree is the
    /// assignments.
    fn cParseLocals(p: *CParser, base: CType) !*CStmt {
        var inits: std.ArrayList(*CStmt) = .empty;
        while (true) {
            const n = try cDeclare(p, try cParseDeclarator(p, base));
            if (p.sees("=") and p.locals.items[n].type == .array) {
                // `char s[16] = "hi";` copies the string in; our dialect
                // doesn't do that for local arrays: assign the elements
                return error.ArrayInitializer;
            }
            if (p.eat("=")) {
                const target = try p.new(.{ .local = n });
                const assign = try p.new(.{ .assign = .{ .target = target, .value = try p.parseAssign() } });
                try inits.append(p.alloc, try cNewStmt(p, .{ .expr = assign }));
            }
            if (!p.eat(",")) break;
        }
        try p.expect(";");
        return cNewStmt(p, .{ .block = inits.items });
    }

    /// The statements up to the closing brace; the opening one has been
    /// read. Whatever they declare can be seen until the block ends.
    fn cParseBlock(p: *CParser) anyerror!*CStmt {
        return cParseBlockFrom(p, p.scope.items.len);
    }

    /// cParseBlock, where this block's own names start at `start` in the
    /// scope. A function's body starts at 0, so that its parameters count
    /// as declared in it: in C, `int f(int a) { int a; }` declares a twice.
    fn cParseBlockFrom(p: *CParser, start: usize) anyerror!*CStmt {
        const outer_len = p.scope.items.len;
        const outer_start = p.block_start;
        p.block_start = start;
        var list: std.ArrayList(*CStmt) = .empty;
        while (!p.eat("}")) {
            if (p.peek().kind == .eof) return error.SyntaxError;
            try list.append(p.alloc, try cParseStmt(p));
        }
        p.scope.items.len = outer_len;
        p.block_start = outer_start;
        return cNewStmt(p, .{ .block = list.items });
    }

    fn cParseStmt(p: *CParser) anyerror!*CStmt {
        if (p.eat("{")) return cParseBlock(p);
        if (p.eat(";")) return cNewStmt(p, .{ .block = &.{} });
        if (p.parseBaseType()) |base| return cParseLocals(p, base);
        if (p.eat("if")) {
            try p.expect("(");
            const cond = try p.parseExpr();
            try p.expect(")");
            const then = try cParseStmt(p);
            // The else is optional. (And in  if (a) if (b) x; else y;  this
            // line is why the else belongs to the NEAREST if: the inner call
            // gets to look for it first.)
            const otherwise: ?*CStmt = if (p.eat("else")) try cParseStmt(p) else null;
            return cNewStmt(p, .{ .@"if" = .{ .cond = cond, .then = then, .otherwise = otherwise } });
        }
        if (p.eat("while")) {
            try p.expect("(");
            const cond = try p.parseExpr();
            try p.expect(")");
            return cNewStmt(p, .{ .loop = .{ .cond = cond, .body = try cParseStmt(p), .step = null } });
        }
        if (p.eat("for")) {
            // for (init; cond; step) body  becomes  { init; loop }. Each of
            // the three parts may be missing. A variable declared in the
            // init lives until the loop ends.
            const outer_len = p.scope.items.len;
            const outer_start = p.block_start;
            p.block_start = outer_len;
            try p.expect("(");
            const init = try cParseStmt(p); // a declaration, an expression statement, or just ;
            const cond: ?*CExpr = if (p.sees(";")) null else try p.parseExpr();
            try p.expect(";");
            const step: ?*CExpr = if (p.sees(")")) null else try p.parseExpr();
            try p.expect(")");
            const body = try cParseStmt(p);
            p.scope.items.len = outer_len;
            p.block_start = outer_start;
            const loop = try cNewStmt(p, .{ .loop = .{ .cond = cond, .body = body, .step = step } });
            const both = try p.alloc.alloc(*CStmt, 2);
            both[0] = init;
            both[1] = loop;
            return cNewStmt(p, .{ .block = both });
        }
        if (p.eat("return")) {
            const value: ?*CExpr = if (p.sees(";")) null else try p.parseExpr();
            try p.expect(";");
            return cNewStmt(p, .{ .ret = value });
        }
        if (p.eat("break")) {
            try p.expect(";");
            return cNewStmt(p, .brk);
        }
        if (p.eat("continue")) {
            try p.expect(";");
            return cNewStmt(p, .cont);
        }
        const e = try p.parseExpr();
        try p.expect(";");
        return cNewStmt(p, .{ .expr = e });
    }

    /// A whole file. `p` must have an arena for its allocator.
    fn cParseUnit(p: *CParser) !CUnit {
        var functions: std.ArrayList(CFunction) = .empty;
        var globals: std.ArrayList(CGlobal) = .empty;
        var declared: std.ArrayList(CDeclared) = .empty;
        while (p.peek().kind != .eof) {
            const external = p.eat("extern");
            const base = p.parseBaseType() orelse return error.SyntaxError;
            const first = try cParseDeclarator(p, base);
            if (!p.eat("(")) {
                // global variables: `int x = 1, y;`
                var v = first;
                while (true) {
                    const init: ?*CExpr = if (p.eat("=")) try p.parseBinary(1) else null;
                    try globals.append(p.alloc, .{ .name = v.name, .type = v.type, .init = init, .external = external });
                    if (!p.eat(",")) break;
                    v = try cParseDeclarator(p, base);
                }
                try p.expect(";");
                continue;
            }
            // a function: its parameters are its first locals
            p.locals = .empty;
            p.scope = .empty;
            p.block_start = 0;
            if (!p.eat(")")) {
                if (p.sees("void") and p.toks[p.at + 1].is(.punct, ")")) {
                    p.at += 2; // f(void): no parameters
                } else {
                    while (true) {
                        const param_base = p.parseBaseType() orelse return error.SyntaxError;
                        _ = try cDeclare(p, try cParseDeclarator(p, param_base));
                        if (!p.eat(",")) break;
                    }
                    try p.expect(")");
                }
            }
            const params: u32 = @intCast(p.locals.items.len);
            if (p.eat(";")) {
                // only a promise that the function exists somewhere; what it
                // returns still matters to whoever calls it (228)
                try declared.append(p.alloc, .{ .name = first.name, .ret = first.type });
                continue;
            }
            try p.expect("{");
            const body = try cParseBlockFrom(p, 0);
            try functions.append(p.alloc, .{ .name = first.name, .ret = first.type, .locals = p.locals.items, .params = params, .body = body });
        }
        return .{ .functions = functions.items, .globals = globals.items, .declared = declared.items };
    }

    /// Parses C source. Everything is allocated in `arena`. If it fails and
    /// `err_line` isn't null, the line of the mistake is put there.
    fn cParse(arena: std.mem.Allocator, source: []const u8, err_line: ?*u32) !CUnit {
        var p: CParser = .{ .toks = try cLex(arena, source), .alloc = arena };
        return cParseUnit(&p) catch |err| {
            if (err_line) |l| l.* = p.line();
            return err;
        };
    }

    /// A statement as text, on one line.
    fn writeCStmt(w: *std.Io.Writer, s: *const CStmt, locals: []const CVar) !void {
        switch (s.*) {
            .expr => |e| {
                try writeCExpr(w, e, locals);
                try w.writeAll(";");
            },
            .block => |list| {
                try w.writeAll("{");
                for (list) |inner| {
                    try w.writeAll(" ");
                    try writeCStmt(w, inner, locals);
                }
                try w.writeAll(" }");
            },
            .@"if" => |i| {
                try w.writeAll("if ");
                try writeCExpr(w, i.cond, locals);
                try w.writeAll(" ");
                try writeCStmt(w, i.then, locals);
                if (i.otherwise) |o| {
                    try w.writeAll(" else ");
                    try writeCStmt(w, o, locals);
                }
            },
            .loop => |l| {
                try w.writeAll("loop ");
                if (l.cond) |c| try writeCExpr(w, c, locals) else try w.writeAll("forever");
                try w.writeAll(" ");
                try writeCStmt(w, l.body, locals);
                if (l.step) |st| {
                    try w.writeAll(" step ");
                    try writeCExpr(w, st, locals);
                }
            },
            .ret => |value| {
                try w.writeAll("return");
                if (value) |v| {
                    try w.writeAll(" ");
                    try writeCExpr(w, v, locals);
                }
                try w.writeAll(";");
            },
            .brk => try w.writeAll("break;"),
            .cont => try w.writeAll("continue;"),
        }
    }
    const CGen = struct {
        out: *std.Io.Writer,
        alloc: std.mem.Allocator,
        unit: *const CUnit,
        /// The function being generated, and how far below fp each of its
        /// locals is.
        f: *const CFunction = undefined,
        offsets: []u32 = &.{},
        /// Labels handed out so far.
        labels: u32 = 0,
        /// Where `return`, `break` and `continue` jump to right now.
        return_label: u32 = 0,
        break_label: ?u32 = null,
        continue_label: ?u32 = null,
        /// The string constants met so far: they are written out at the end.
        strings: std.ArrayList([]const u8) = .empty,

        /// One instruction.
        fn emit(g: *CGen, comptime fmt: []const u8, args: anytype) !void {
            try g.out.print("        " ++ fmt ++ "\n", args);
        }

        fn newLabel(g: *CGen) u32 {
            g.labels += 1;
            return g.labels;
        }

        fn place(g: *CGen, label: u32) !void {
            try g.out.print(".L{d}:\n", .{label});
        }

        fn push(g: *CGen) !void {
            try g.emit("str r0, [sp, #-4]!", .{});
        }

        fn pop(g: *CGen, reg: u32) !void {
            try g.emit("ldr r{d}, [sp], #4", .{reg});
        }

        /// reg = value. mov can only make "8 bits, rotated" (214); mvn makes
        /// the inverses of those; anything else comes from the literal pool.
        fn constant(g: *CGen, reg: u32, value: u32) !void {
            if (encodeImm(value) != null) {
                try g.emit("mov r{d}, #{d}", .{ reg, value });
            } else if (encodeImm(~value) != null) {
                try g.emit("mvn r{d}, #{d}", .{ reg, ~value });
            } else {
                try g.emit("ldr r{d}, =0x{x}", .{ reg, value });
            }
        }

        /// The type of something that lives in memory. A name that was never
        /// declared is taken for an int.
        fn typeOfTarget(g: *const CGen, e: *const CExpr) CType {
            switch (e.*) {
                .local => |n| return g.f.locals[n].type,
                .global => |name| {
                    for (g.unit.globals) |v| {
                        if (std.mem.eql(u8, v.name, name)) return v.type;
                    }
                    return .int;
                },
                .deref => |d| return if (d.byte) .char else .int,
                else => return .int,
            }
        }

        /// Writes code that leaves the ADDRESS of e in r0.
        fn genAddr(g: *CGen, e: *const CExpr) anyerror!void {
            switch (e.*) {
                .local => |n| {
                    const offset = g.offsets[n];
                    if (encodeImm(offset) != null) {
                        try g.emit("sub r0, fp, #{d}", .{offset});
                    } else {
                        try g.constant(0, offset);
                        try g.emit("sub r0, fp, r0", .{});
                    }
                },
                .global => |name| try g.emit("ldr r0, ={s}", .{name}),
                // The address of *p is... the value of p.
                .deref => |d| try g.genExpr(d.arg),
                .index => return error.NotLowered, // 228 turns a[i] into *(a + i)
                else => return error.NotAssignable,
            }
        }

        /// Writes code that leaves the VALUE of e in r0.
        fn genExpr(g: *CGen, e: *const CExpr) anyerror!void {
            switch (e.*) {
                .num => |n| try g.constant(0, n),
                .str => |s| {
                    try g.emit("ldr r0, =.Lstr{d}", .{g.strings.items.len});
                    try g.strings.append(g.alloc, s);
                },
                .local, .global, .deref => {
                    try g.genAddr(e);
                    switch (g.typeOfTarget(e)) {
                        .array => {}, // an array's value IS its address (228)
                        .char => try g.emit("ldrb r0, [r0]", .{}),
                        else => try g.emit("ldr r0, [r0]", .{}),
                    }
                },
                .index => return error.NotLowered,
                .addr => |target| try g.genAddr(target),
                .unary => |u| {
                    try g.genExpr(u.arg);
                    switch (u.op) {
                        .neg => try g.emit("rsb r0, r0, #0", .{}),
                        .not => try g.emit("mvn r0, r0", .{}),
                        .lnot => {
                            try g.emit("cmp r0, #0", .{});
                            try g.emit("moveq r0, #1", .{});
                            try g.emit("movne r0, #0", .{});
                        },
                    }
                },
                .binary => |b| switch (b.op) {
                    .log_and => {
                        // If the left side is 0, the answer is that 0, and
                        // the right side must not even run.
                        const end = g.newLabel();
                        try g.genExpr(b.lhs);
                        try g.emit("cmp r0, #0", .{});
                        try g.emit("beq .L{d}", .{end});
                        try g.genExpr(b.rhs);
                        try g.emit("cmp r0, #0", .{});
                        try g.emit("movne r0, #1", .{});
                        try g.place(end);
                    },
                    .log_or => {
                        const one = g.newLabel();
                        const end = g.newLabel();
                        try g.genExpr(b.lhs);
                        try g.emit("cmp r0, #0", .{});
                        try g.emit("bne .L{d}", .{one});
                        try g.genExpr(b.rhs);
                        try g.emit("cmp r0, #0", .{});
                        try g.emit("beq .L{d}", .{end});
                        try g.place(one);
                        try g.emit("mov r0, #1", .{});
                        try g.place(end);
                    },
                    else => {
                        // the stack machine: left, push, right, pop
                        try g.genExpr(b.lhs);
                        try g.push();
                        try g.genExpr(b.rhs);
                        try g.pop(1);
                        try g.genOperator(b.op);
                    },
                },
                .assign => |a| {
                    // the address waits on the stack while the value is worked out
                    try g.genAddr(a.target);
                    try g.push();
                    try g.genExpr(a.value);
                    try g.pop(1);
                    if (g.typeOfTarget(a.target) == .char) {
                        try g.emit("strb r0, [r1]", .{});
                        // the value of `c = 300` is what c now holds: 44
                        try g.emit("and r0, r0, #255", .{});
                    } else {
                        try g.emit("str r0, [r1]", .{});
                    }
                    // r0 still holds the value: that is what `a = b = c` needs
                },
                .call => |c| {
                    if (c.args.len > 4) return error.TooManyArguments;
                    // Work the arguments out one by one, onto the stack. (Not
                    // straight into r0 to r3: working out the second argument
                    // would destroy the first.)
                    for (c.args) |arg| {
                        try g.genExpr(arg);
                        try g.push();
                    }
                    // Then pop them into place. The LAST one pushed is on top.
                    var reg = c.args.len;
                    while (reg > 0) {
                        reg -= 1;
                        try g.pop(@intCast(reg));
                    }
                    try g.emit("bl {s}", .{c.name});
                },
                .cast => |c| {
                    try g.genExpr(c.arg);
                    if (c.to == .char) try g.emit("and r0, r0, #255", .{});
                },
            }
        }

        /// The left value is in r1, the right one in r0. The result goes to r0.
        fn genOperator(g: *CGen, op: CBinary) !void {
            switch (op) {
                .add => try g.emit("add r0, r1, r0", .{}),
                .sub => try g.emit("sub r0, r1, r0", .{}),
                .mul => try g.emit("mul r0, r1, r0", .{}),
                .div, .mod => {
                    // The processor can't divide. A function does it (230),
                    // and wants the left value in r0 and the right in r1.
                    try g.emit("mov r2, r0", .{});
                    try g.emit("mov r0, r1", .{});
                    try g.emit("mov r1, r2", .{});
                    try g.emit("bl {s}", .{if (op == .div) "__divsi3" else "__modsi3"});
                },
                .shl => try g.emit("mov r0, r1, lsl r0", .{}),
                .shr => try g.emit("mov r0, r1, asr r0", .{}),
                .bit_and => try g.emit("and r0, r1, r0", .{}),
                .bit_xor => try g.emit("eor r0, r1, r0", .{}),
                .bit_or => try g.emit("orr r0, r1, r0", .{}),
                .lt, .le, .gt, .ge, .eq, .ne => {
                    // A comparison's value is 1 or 0: compare, assume 0, and
                    // then conditionally make it 1. The condition is the
                    // operator's own name: movlt, movle, ...
                    try g.emit("cmp r1, r0", .{});
                    try g.emit("mov r0, #0", .{});
                    try g.emit("mov{s} r0, #1", .{@tagName(op)});
                },
                .log_and, .log_or => unreachable,
            }
        }

        fn genStmt(g: *CGen, s: *const CStmt) anyerror!void {
            switch (s.*) {
                .expr => |e| try g.genExpr(e),
                .block => |list| for (list) |inner| try g.genStmt(inner),
                .@"if" => |i| {
                    const otherwise = g.newLabel();
                    const end = g.newLabel();
                    try g.genExpr(i.cond);
                    try g.emit("cmp r0, #0", .{});
                    try g.emit("beq .L{d}", .{otherwise});
                    try g.genStmt(i.then);
                    try g.emit("b .L{d}", .{end});
                    try g.place(otherwise);
                    if (i.otherwise) |o| try g.genStmt(o);
                    try g.place(end);
                },
                .loop => |l| {
                    //  top:   if the condition is 0, go to end
                    //         the body
                    //  next:  the step      <- `continue` comes here
                    //         go to top
                    //  end:                 <- `break` comes here
                    const top = g.newLabel();
                    const next = g.newLabel();
                    const end = g.newLabel();
                    const outer_break = g.break_label;
                    const outer_continue = g.continue_label;
                    g.break_label = end;
                    g.continue_label = next;
                    try g.place(top);
                    if (l.cond) |cond| {
                        try g.genExpr(cond);
                        try g.emit("cmp r0, #0", .{});
                        try g.emit("beq .L{d}", .{end});
                    }
                    try g.genStmt(l.body);
                    try g.place(next);
                    if (l.step) |st| try g.genExpr(st);
                    try g.emit("b .L{d}", .{top});
                    try g.place(end);
                    g.break_label = outer_break;
                    g.continue_label = outer_continue;
                },
                .ret => |value| {
                    if (value) |v| try g.genExpr(v);
                    try g.emit("b .L{d}", .{g.return_label});
                },
                .brk => try g.emit("b .L{d}", .{g.break_label orelse return error.NotInLoop}),
                .cont => try g.emit("b .L{d}", .{g.continue_label orelse return error.NotInLoop}),
            }
        }

        fn genFunction(g: *CGen, f: *const CFunction) !void {
            if (f.params > 4) return error.TooManyArguments;
            g.f = f;
            g.return_label = g.newLabel();
            // Lay out the frame: each local goes below the ones before it.
            // Everything takes a multiple of 4 bytes, so words stay aligned.
            g.offsets = try g.alloc.alloc(u32, f.locals.len);
            var frame_size: u32 = 0;
            for (f.locals, g.offsets) |v, *offset| {
                frame_size += alignUp(cSizeOf(v.type), 4);
                offset.* = frame_size;
            }

            try g.out.print("{s}:\n", .{f.name});
            // the prologue
            try g.emit("str lr, [sp, #-4]!", .{});
            try g.emit("str fp, [sp, #-4]!", .{});
            try g.emit("mov fp, sp", .{});
            if (encodeImm(frame_size) != null) {
                try g.emit("sub sp, sp, #{d}", .{frame_size});
            } else {
                try g.constant(12, frame_size);
                try g.emit("sub sp, sp, r12", .{});
            }
            // the parameters arrive in registers, and are locals like any other
            for (0..f.params) |n| {
                try g.emit("str r{d}, [fp, #-{d}]", .{ n, g.offsets[n] });
            }
            try g.genStmt(f.body);
            // The epilogue: drop the locals, restore fp, and pop the return
            // address straight into pc.
            try g.place(g.return_label);
            try g.emit("mov sp, fp", .{});
            try g.emit("ldr fp, [sp], #4", .{});
            try g.emit("ldr pc, [sp], #4", .{});
            try g.emit(".ltorg", .{}); // the function's constants: nothing runs into them here
        }

        /// The value of a global's initializer, if it is a number.
        fn constantValue(e: *const CExpr) ?u32 {
            return switch (e.*) {
                .num => |n| n,
                .unary => |u| blk: {
                    const v = constantValue(u.arg) orelse break :blk null;
                    break :blk switch (u.op) {
                        .neg => 0 -% v,
                        .not => ~v,
                        .lnot => @intFromBool(v == 0),
                    };
                },
                .cast => |c| constantValue(c.arg),
                else => null,
            };
        }

        fn genGlobal(g: *CGen, v: CGlobal) !void {
            if (v.external) return; // somebody else's: the linker will find it
            try g.out.print("{s}:\n", .{v.name});
            if (v.init) |init| {
                if (init.* == .str and v.type == .array) {
                    // char s[16] = "hi": the characters themselves, then zeros
                    const len = cStringLength(init.str);
                    const size = cSizeOf(v.type);
                    if (v.type.array.elem.* != .char or len + 1 > size) return error.BadInitializer;
                    try g.emit(".asciz \"{s}\"", .{init.str});
                    if (size > len + 1) try g.emit(".space {d}", .{size - len - 1});
                } else if (init.* == .str) {
                    try g.emit(".word .Lstr{d}", .{g.strings.items.len});
                    try g.strings.append(g.alloc, init.str);
                } else {
                    const value = constantValue(init) orelse return error.NotConstant;
                    try g.emit("{s} 0x{x}", .{ if (v.type == .char) ".byte" else ".word", value });
                }
            } else {
                try g.emit(".space {d}", .{cSizeOf(v.type)});
            }
            try g.emit(".align 2", .{});
        }
    };

    /// How many characters the text of a string literal stands for: each
    /// escape (\n, \", ...) is two characters of text and one of string.
    fn cStringLength(text: []const u8) u32 {
        var n: u32 = 0;
        var i: usize = 0;
        while (i < text.len) : (i += 1) {
            if (text[i] == '\\') i += 1;
            n += 1;
        }
        return n;
    }

    /// The assembly for a parsed file. The caller frees it.
    fn cGenerate(alloc: std.mem.Allocator, unit: *const CUnit) ![]u8 {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        var out: std.Io.Writer.Allocating = .init(alloc);
        errdefer out.deinit();
        var g: CGen = .{ .out = &out.writer, .alloc = arena.allocator(), .unit = unit };
        for (unit.functions) |*f| try g.genFunction(f);
        for (unit.globals) |v| try g.genGlobal(v);
        for (g.strings.items, 0..) |s, n| {
            try out.writer.print(".Lstr{d}:\n        .asciz \"{s}\"\n        .align 2\n", .{ n, s });
        }
        return out.toOwnedSlice();
    }

    /// What runs first: set up a stack at the top of 64 KB, call main, and
    /// stop. main's result is left in r0.
    const c_start =
        \\_start: mov   sp, #0x10000
        \\        bl    main
        \\        swi   0
        \\
    ;

    const CRun = struct { result: u32, output: []u8 };

    /// Assembles `asm_source` (after c_start), runs it on the emulator with
    /// `input` at the UART, and returns main's result and what was sent. The
    /// caller frees the output.
    fn runAssembly(gpa: std.mem.Allocator, asm_source: []const u8, input: []const u8) !CRun {
        const whole = try std.mem.concat(gpa, u8, &.{ c_start, asm_source });
        defer gpa.free(whole);
        var line_no: usize = 0;
        var prog = assemble(gpa, whole, 0, &line_no) catch |err| {
            var lines = std.mem.splitScalar(u8, whole, '\n');
            var n: usize = 1;
            while (lines.next()) |text| : (n += 1) {
                if (n == line_no) std.debug.print("the assembler says {s} about line {d} of the compiler's output:\n{s}\n", .{ @errorName(err), n, text });
            }
            return err;
        };
        defer prog.deinit(gpa);
        var board = try Board.init(gpa, 0x10000);
        defer board.deinit();
        board.load(0, prog.code);
        board.uart_in = input;
        var cpu: Cpu = .{};
        const event = cpu.run(&board, 5_000_000) orelse return error.RanTooLong;
        if (event != .swi) {
            std.debug.print("the program stopped at pc = 0x{x}: {any}\n", .{ cpu.r[PC], event });
            return error.ProgramCrashed;
        }
        return .{ .result = cpu.r[0], .output = try gpa.dupe(u8, board.uart_out.items) };
    }
    /// What a pointer or an array is made of. null: `t` is neither.
    fn cElementOf(t: CType) ?CType {
        return switch (t) {
            .ptr => |pointee| pointee.*,
            .array => |a| a.elem.*,
            else => null,
        };
    }

    /// How far apart two neighbouring elements are. (A void* counts in bytes.)
    fn cStride(element: CType) u32 {
        return @max(1, cSizeOf(element));
    }

    const c_char_type: CType = .char;

    const CLower = struct {
        /// An arena: new nodes and new types are made here.
        alloc: std.mem.Allocator,
        unit: *const CUnit,
        f: *const CFunction,

        fn pointerTo(lo: *CLower, t: CType) !CType {
            const pointee = try lo.alloc.create(CType);
            pointee.* = t;
            return .{ .ptr = pointee };
        }

        fn typeOf(lo: *CLower, e: *const CExpr) anyerror!CType {
            switch (e.*) {
                .num, .unary => return .int,
                .str => return .{ .ptr = &c_char_type },
                .local => |n| return lo.f.locals[n].type,
                .global => |name| {
                    for (lo.unit.globals) |v| {
                        if (std.mem.eql(u8, v.name, name)) return v.type;
                    }
                    return .int;
                },
                // *p is what p points at. (Of something that is no pointer:
                // an int. C would refuse; we let it through.)
                .deref => |d| return cElementOf(try lo.typeOf(d.arg)) orelse .int,
                .addr => |target| return lo.pointerTo(try lo.typeOf(target)),
                .index => |x| return cElementOf(try lo.typeOf(x.base)) orelse .int,
                .assign => |a| return lo.typeOf(a.target),
                .cast => |c| return c.to,
                .call => |c| {
                    for (lo.unit.functions) |f| {
                        if (std.mem.eql(u8, f.name, c.name)) return f.ret;
                    }
                    // defined elsewhere (another file, assembly, the libc), and
                    // declared here
                    for (lo.unit.declared) |f| {
                        if (std.mem.eql(u8, f.name, c.name)) return f.ret;
                    }
                    return .int; // never declared: C's old rule, an int
                },
                .binary => |b| {
                    if (b.op != .add and b.op != .sub) return .int;
                    const left = cElementOf(try lo.typeOf(b.lhs));
                    const right = cElementOf(try lo.typeOf(b.rhs));
                    // pointer - pointer is a count. Otherwise, a sum with a
                    // pointer (or an array) in it is a pointer to the same
                    // kind of element.
                    if (left != null and right != null) return .int;
                    if (left orelse right) |element| return lo.pointerTo(element);
                    return .int;
                },
            }
        }

        fn new(lo: *CLower, e: CExpr) !*CExpr {
            const node = try lo.alloc.create(CExpr);
            node.* = e;
            return node;
        }

        /// e * stride, or just e when the stride is 1.
        fn scaled(lo: *CLower, e: *CExpr, stride: u32) !*CExpr {
            if (stride == 1) return e;
            return lo.new(.{ .binary = .{ .op = .mul, .lhs = e, .rhs = try lo.new(.{ .num = stride }) } });
        }

        /// Rewrites the tree under e, in place.
        fn lower(lo: *CLower, e: *CExpr) anyerror!void {
            switch (e.*) {
                .num, .str, .local, .global => {},
                .unary => |u| try lo.lower(u.arg),
                .addr => |target| try lo.lower(target),
                .cast => |c| try lo.lower(c.arg),
                .call => |c| for (c.args) |arg| try lo.lower(arg),
                .assign => |a| {
                    // an array is a place, not a value that can be replaced
                    if (try lo.typeOf(a.target) == .array) return error.NotAssignable;
                    try lo.lower(a.target);
                    try lo.lower(a.value);
                },
                .deref => |*d| {
                    try lo.lower(d.arg);
                    // one byte, if what the pointer points at is a char
                    const element = cElementOf(try lo.typeOf(d.arg)) orelse CType.int;
                    d.byte = element == .char;
                },
                .index => |x| {
                    // a[i] is *(a + i). Make that tree, and lower IT: the
                    // sum still needs its scaling, the * its size.
                    const sum = try lo.new(.{ .binary = .{ .op = .add, .lhs = x.base, .rhs = x.at } });
                    e.* = .{ .deref = .{ .arg = sum } };
                    try lo.lower(e);
                },
                .binary => |*b| {
                    try lo.lower(b.lhs);
                    try lo.lower(b.rhs);
                    if (b.op != .add and b.op != .sub) return;
                    const left = cElementOf(try lo.typeOf(b.lhs));
                    const right = cElementOf(try lo.typeOf(b.rhs));
                    if (left != null and right != null) {
                        if (b.op == .add) return error.AddingPointers;
                        // pointer - pointer: the bytes between them, divided
                        // by the stride. A shift does the dividing, so only
                        // strides that are powers of 2 (1 and 4: char and int)
                        // are allowed: an int[10] is 40 bytes.
                        const stride = cStride(left.?);
                        if (stride != cStride(right.?) or !std.math.isPowerOfTwo(stride)) return error.PointerDifference;
                        if (stride > 1) {
                            const bytes = try lo.new(e.*);
                            e.* = .{ .binary = .{ .op = .shr, .lhs = bytes, .rhs = try lo.new(.{ .num = std.math.log2_int(u32, stride) }) } };
                        }
                    } else if (left) |element| {
                        // pointer + n, pointer - n: n counts elements
                        b.rhs = try lo.scaled(b.rhs, cStride(element));
                    } else if (right) |element| {
                        // n + pointer
                        if (b.op == .sub) return error.SubtractingPointer;
                        b.lhs = try lo.scaled(b.lhs, cStride(element));
                    }
                },
            }
        }

        fn lowerStmt(lo: *CLower, s: *CStmt) anyerror!void {
            switch (s.*) {
                .expr => |e| try lo.lower(e),
                .block => |list| for (list) |inner| try lo.lowerStmt(inner),
                .@"if" => |i| {
                    try lo.lower(i.cond);
                    try lo.lowerStmt(i.then);
                    if (i.otherwise) |o| try lo.lowerStmt(o);
                },
                .loop => |l| {
                    if (l.cond) |cond| try lo.lower(cond);
                    try lo.lowerStmt(l.body);
                    if (l.step) |st| try lo.lower(st);
                },
                .ret => |value| if (value) |v| try lo.lower(v),
                .brk, .cont => {},
            }
        }
    };

    /// The whole compiler: C in, assembly out. The caller frees the
    /// assembly. If it fails and `err_line` isn't null, the line of a syntax
    /// error is put there.
    fn cCompile(gpa: std.mem.Allocator, source: []const u8, err_line: ?*u32) ![]u8 {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const unit = try cParse(arena.allocator(), source, err_line);
        for (unit.functions) |*f| {
            var lo: CLower = .{ .alloc = arena.allocator(), .unit = &unit, .f = f };
            try lo.lowerStmt(f.body);
        }
        return cGenerate(gpa, &unit);
    }

    /// Compiles C, puts `assembly` after it (for functions written by hand),
    /// and runs the lot on the emulator. The caller frees the output.
    fn cRun(gpa: std.mem.Allocator, source: []const u8, assembly: []const u8, input: []const u8) !CRun {
        var line: u32 = 0;
        const compiled = cCompile(gpa, source, &line) catch |err| {
            std.debug.print("the compiler says {s} (if it is about syntax: line {d})\n", .{ @errorName(err), line });
            return err;
        };
        defer gpa.free(compiled);
        const whole = try std.mem.concat(gpa, u8, &.{ compiled, assembly });
        defer gpa.free(whole);
        return runAssembly(gpa, whole, input);
    }
    const RelocKind = enum { abs32, call24 };

    const Reloc = struct {
        /// The offset, in the object's code, of the word to patch.
        site: u32,
        kind: RelocKind,
        name: []const u8,
    };

    const ObjSymbol = struct { name: []const u8, offset: u32, local: bool };

    const Object = struct {
        code: []const u8,
        symbols: []const ObjSymbol,
        relocs: []const Reloc,
        /// Everything above lives here.
        arena: std.heap.ArenaAllocator,

        fn deinit(o: *Object) void {
            o.arena.deinit();
        }

        fn find(o: *const Object, name: []const u8) ?u32 {
            for (o.symbols) |sym| {
                if (std.mem.eql(u8, sym.name, name)) return sym.offset;
            }
            return null;
        }
    };

    /// Assembles one file of a program into an object.
    fn assembleObject(gpa: std.mem.Allocator, source: []const u8, err_line: ?*usize) !Object {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();
        var uses: std.ArrayList(SymbolUse) = .empty;
        const prog = try assembleNoting(alloc, source, 0, err_line, &uses);

        // Names given to plain numbers with .equ are not places in the code.
        var numbers: std.StringHashMapUnmanaged(void) = .empty;
        var lines = Lines.init(source);
        while (lines.next()) |text| {
            var sc: Scanner = .{ .text = text };
            const first = sc.word();
            if (std.mem.eql(u8, first, ".equ") or std.mem.eql(u8, first, ".set")) try numbers.put(alloc, sc.word(), {});
        }

        var symbols: std.ArrayList(ObjSymbol) = .empty;
        var it = prog.syms.map.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (numbers.contains(name)) continue;
            try symbols.append(alloc, .{ .name = try alloc.dupe(u8, name), .offset = entry.value_ptr.*, .local = std.mem.startsWith(u8, name, ".L") });
        }

        var relocs: std.ArrayList(Reloc) = .empty;
        for (uses.items) |use| {
            if (numbers.contains(use.name)) continue;
            const name = try alloc.dupe(u8, use.name);
            if (use.absolute) {
                try relocs.append(alloc, .{ .site = use.site, .kind = .abs32, .name = name });
            } else if (!prog.syms.map.contains(use.name)) {
                // relative, to a name from another file: only a branch can be patched
                const insn = prog.word(use.site);
                if (insn >> 25 & 0b111 != 0b101) return error.UndefinedSymbol;
                try relocs.append(alloc, .{ .site = use.site, .kind = .call24, .name = name });
            }
        }
        return .{ .code = prog.code, .symbols = symbols.items, .relocs = relocs.items, .arena = arena };
    }

    /// A linked program.
    const Image = struct {
        code: []u8,
        base: u32,
        /// Every global symbol's final address.
        symbols: std.StringHashMapUnmanaged(u32),

        fn deinit(im: *Image, alloc: std.mem.Allocator) void {
            alloc.free(im.code);
            im.symbols.deinit(alloc);
        }
    };

    /// Links the objects, in order, into a program that runs at `base`.
    /// After error.UndefinedSymbol or error.DuplicateSymbol, `culprit` (if
    /// not null) holds the name.
    fn linkObjects(alloc: std.mem.Allocator, objects: []const Object, base: u32, culprit: ?*[]const u8) !Image {
        // 1. Place. Each object starts at the next multiple of 4 after the
        //    one before it.
        const starts = try alloc.alloc(u32, objects.len);
        defer alloc.free(starts);
        var end = base;
        for (objects, starts) |o, *start| {
            start.* = alignUp(end, 4);
            end = start.* + @as(u32, @intCast(o.code.len));
        }

        // 2. The table of global symbols.
        var symbols: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer symbols.deinit(alloc);
        for (objects, starts) |o, start| {
            for (o.symbols) |sym| {
                if (sym.local) continue;
                if (symbols.contains(sym.name)) {
                    if (culprit) |c| c.* = sym.name;
                    return error.DuplicateSymbol;
                }
                try symbols.put(alloc, sym.name, start + sym.offset);
            }
        }

        // 3. Copy the code, and patch.
        const code = try alloc.alloc(u8, end - base);
        errdefer alloc.free(code);
        @memset(code, 0);
        for (objects, starts) |o, start| {
            @memcpy(code[start - base ..][0..o.code.len], o.code);
            for (o.relocs) |reloc| {
                // The object's own symbols come first: that is how a local
                // label is found at all, and it can't be hidden by another file's.
                const target: u32 = if (o.find(reloc.name)) |offset|
                    start + offset
                else
                    symbols.get(reloc.name) orelse {
                        if (culprit) |c| c.* = reloc.name;
                        return error.UndefinedSymbol;
                    };
                const site = start + reloc.site; // the word's own final address
                const word = code[site - base ..][0..4];
                switch (reloc.kind) {
                    .abs32 => std.mem.writeInt(u32, word, target, .little),
                    .call24 => {
                        // Keep the instruction's top byte (the condition and
                        // "this is a branch"). The low 24 bits become the
                        // distance in WORDS from pc, and pc reads as the
                        // instruction's address + 8.
                        const insn = std.mem.readInt(u32, word, .little);
                        const distance = target -% (site +% 8);
                        std.mem.writeInt(u32, word, (insn & 0xff000000) | (distance >> 2 & 0x00ffffff), .little);
                    },
                }
            }
        }
        return .{ .code = code, .base = base, .symbols = symbols };
    }

    /// Runs a program that was linked to start at address 0, until a swi.
    /// The caller frees the output.
    fn runImage(gpa: std.mem.Allocator, code: []const u8, input: []const u8) !CRun {
        var board = try Board.init(gpa, 0x10000);
        defer board.deinit();
        board.load(0, code);
        board.uart_in = input;
        var cpu: Cpu = .{};
        const event = cpu.run(&board, 20_000_000) orelse return error.RanTooLong;
        if (event != .swi) {
            std.debug.print("the program stopped at pc = 0x{x}: {any}\n", .{ cpu.r[PC], event });
            return error.ProgramCrashed;
        }
        return .{ .result = cpu.r[0], .output = try gpa.dupe(u8, board.uart_out.items) };
    }

    /// The toolchain, end to end: compiles each C file and assembles each
    /// assembly file on its own, and links them all, c_start first, to run
    /// at `base`. The caller frees the result.
    fn buildProgram(gpa: std.mem.Allocator, c_files: []const []const u8, asm_files: []const []const u8, base: u32) ![]u8 {
        return buildProgramWith(gpa, c_start, c_files, asm_files, base);
    }

    /// buildProgram(), with other start-up code than c_start in front.
    fn buildProgramWith(gpa: std.mem.Allocator, start: []const u8, c_files: []const []const u8, asm_files: []const []const u8, base: u32) ![]u8 {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const alloc = arena.allocator();
        var objects: std.ArrayList(Object) = .empty;
        try objects.append(alloc, try assembleObject(alloc, start, null));
        for (c_files, 1..) |source, n| {
            var c_line: u32 = 0;
            const text = cCompile(alloc, source, &c_line) catch |err| {
                std.debug.print("C file {d}: the compiler says {s} (if it is about syntax: line {d})\n", .{ n, @errorName(err), c_line });
                return err;
            };
            var line: usize = 0;
            try objects.append(alloc, assembleObject(alloc, text, &line) catch |err| {
                std.debug.print("C file {d}: the assembler says {s} about line {d} of the compiler's output\n", .{ n, @errorName(err), line });
                return err;
            });
        }
        for (asm_files, 1..) |source, n| {
            var line: usize = 0;
            try objects.append(alloc, assembleObject(alloc, source, &line) catch |err| {
                std.debug.print("assembly file {d}, line {d}: {s}\n", .{ n, line, @errorName(err) });
                return err;
            });
        }
        var culprit: []const u8 = "";
        const image = linkObjects(alloc, objects.items, base, &culprit) catch |err| {
            std.debug.print("the linker says {s}: {s}\n", .{ @errorName(err), culprit });
            return err;
        };
        return gpa.dupe(u8, image.code);
    }
    /// udiv(n, d): n / d for n >= 0 and d > 0, by long division. Work from
    /// bit 30 down (bit 31 of a number that isn't negative is 0). Remember
    /// that this is the function `/` is made of: it can't use `/` or `%`
    /// itself.
    const libc_udiv =
        \\int udiv(int n, int d) {
        \\    int q = 0;
        \\    int r = 0;
        \\    for (int i = 30; i >= 0; i--) {
        \\        r = (r << 1) | ((n >> i) & 1);
        \\        if (r >= d) {
        \\            r -= d;
        \\            q = q | (1 << i);
        \\        }
        \\    }
        \\    return q;
        \\}
        \\
    ;

    const libc_division =
        \\/* Division, for a processor that has none. */
        \\
    ++ libc_udiv ++
        \\/* C rounds towards zero: -7 / 2 is -3, and the remainder has the
        \\   sign of the left side: -7 % 2 is -1. (Dividing by 0 gives a
        \\   meaningless number, not an error: C allows that.)
        \\
        \\   One int has no positive twin: -2147483648, whose negation is
        \\   itself. As a divisor it goes into nothing but itself. As the
        \\   left side, one b is taken off it before negating, and counted
        \\   afterwards. */
        \\int __divsi3(int a, int b) {
        \\    int negative = 0;
        \\    int taken = 0;
        \\    if (b < 0) {
        \\        if (b == -b) return a == b;
        \\        b = -b;
        \\        negative = !negative;
        \\    }
        \\    if (a < 0) {
        \\        if (a == -a) { a += b; taken = 1; }
        \\        a = -a;
        \\        negative = !negative;
        \\    }
        \\    int q = udiv(a, b) + taken;
        \\    if (negative) return -q;
        \\    return q;
        \\}
        \\int __modsi3(int a, int b) {
        \\    return a - __divsi3(a, b) * b;      /* what the division left over */
        \\}
        \\
    ;

    /// strcmp(a, b): 0 if the strings are the same; otherwise negative if a
    /// comes first in the dictionary, positive if b does. Walk both while
    /// their characters are equal, stopping at the end; the answer is the
    /// difference of the two characters where the walk stopped.
    const libc_strcmp =
        \\int strcmp(char *a, char *b) {
        \\    while (*a && *a == *b) {
        \\        a++;
        \\        b++;
        \\    }
        \\    return *a - *b;
        \\}
        \\
    ;

    const libc_strings =
        \\int strlen(char *s) {
        \\    int n = 0;
        \\    while (s[n]) n++;
        \\    return n;
        \\}
        \\char *strcpy(char *to, char *from) {
        \\    char *start = to;
        \\    while (*to++ = *from++) ;
        \\    return start;
        \\}
        \\char *memcpy(char *to, char *from, int n) {
        \\    for (int i = 0; i < n; i++) to[i] = from[i];
        \\    return to;
        \\}
        \\char *memset(char *to, int value, int n) {
        \\    for (int i = 0; i < n; i++) to[i] = value;
        \\    return to;
        \\}
        \\
    ++ libc_strcmp;

    /// print_int(n): n in decimal, through putchar, with a '-' in front if
    /// it is negative. The digit that n % 10 gives is the LAST one: so first
    /// print everything before it (that is n / 10, if there is anything),
    /// and then this digit. '0' + 7 is the character '7'.
    ///
    /// For a negative n, don't start with n = -n: the most negative int,
    /// -2147483648, has no positive twin, and -n is n again. Take its last
    /// digit off while it is still negative instead: -257 % 10 is -7, so
    /// the digit is '0' - n % 10, and what comes before it is -(n / 10),
    /// which is positive and always fits.
    const libc_print_int =
        \\int print_int(int n) {
        \\    if (n < 0) {
        \\        putchar('-');
        \\        if (n <= -10) print_int(-(n / 10));
        \\        putchar('0' - n % 10);
        \\        return 0;
        \\    }
        \\    if (n >= 10) print_int(n / 10);
        \\    putchar('0' + n % 10);
        \\    return 0;
        \\}
        \\
    ;

    const libc_io =
        \\/* The UART (222): word 0 sends, word 1 is the status, word 2 receives. */
        \\int putchar(int c) {
        \\    int *uart = (int *)0x10000000;
        \\    while ((uart[1] & 1) == 0) ;      /* wait until it can send */
        \\    uart[0] = c;
        \\    return c;
        \\}
        \\int getchar() {
        \\    int *uart = (int *)0x10000000;
        \\    while ((uart[1] & 2) == 0) ;      /* wait until a byte is there */
        \\    return uart[2];
        \\}
        \\int puts(char *s) {
        \\    while (*s) putchar(*s++);
        \\    return 0;
        \\}
        \\int print_hex(int n) {
        \\    for (int shift = 28; shift >= 0; shift -= 4) putchar("0123456789abcdef"[(n >> shift) & 15]);
        \\    return 0;
        \\}
        \\
    ++ libc_print_int;

    /// Inside malloc: the search for a free block of at least `words` words.
    /// `link` points at the word that holds the address of the next free
    /// block to look at (to begin with, that word is the variable free_list
    /// itself). While there is a block there:
    ///   - if it is big enough (its size is in block[0]): take it out of the
    ///     chain, by making *link skip to the block after it (block[1]), and
    ///     return the address of its word 1, as a char *;
    ///   - otherwise move on: link becomes the address of this block's own
    ///     "next" word.
    const libc_first_fit =
        \\    while (*link) {
        \\        int *block = *link;
        \\        if (block[0] >= words) {
        \\            *link = (int *)block[1];
        \\            return (char *)(block + 1);
        \\        }
        \\        link = (int **)(block + 1);
        \\    }
        \\
    ;

    const libc_memory =
        \\int heap[2048];         /* 8 KB to hand out */
        \\int heap_used;          /* how many of its words have been */
        \\int *free_list;         /* the blocks that came back */
        \\
        \\char *malloc(int bytes) {
        \\    int words = (bytes + 3) >> 2;
        \\    if (words < 1) words = 1;         /* a free block needs one word, for the chain */
        \\    int **link = &free_list;
        \\
    ++ libc_first_fit ++
        \\    /* nothing fits: cut a new block off the heap */
        \\    if (heap_used + 1 + words > 2048) return 0;
        \\    int *fresh = heap + heap_used;
        \\    heap_used += 1 + words;
        \\    fresh[0] = words;
        \\    return (char *)(fresh + 1);
        \\}
        \\int free(char *p) {
        \\    if (p == 0) return 0;             /* what a failed malloc returned: nothing to give back */
        \\    int *block = (int *)p - 1;        /* back to the size word */
        \\    block[1] = (int)free_list;        /* chain it in at the front */
        \\    free_list = block;
        \\    return 0;
        \\}
        \\
    ;

    /// The library, as one C file.
    const libc_c = libc_division ++ libc_strings ++ libc_io ++ libc_memory;

    /// Compiles `program` (C), links it with the library, and runs it on the
    /// emulator. The caller frees the output.
    fn runC(gpa: std.mem.Allocator, program: []const u8, input: []const u8) !CRun {
        const image = try buildProgram(gpa, &.{ program, libc_c }, &.{}, 0);
        defer gpa.free(image);
        return runImage(gpa, image, input);
    }
    /// Runs Verilog source in Icarus Verilog and returns everything the
    /// simulation printed. error.NoSimulator when iverilog isn't installed.
    fn simulate(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
        const io = std.testing.io;
        var arena = std.heap.ArenaAllocator.init(gpa); // for everything but the result
        defer arena.deinit();
        const alloc = arena.allocator();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "design.v", .data = source });
        var dir_buf: [4096]u8 = undefined;
        const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
        const v_path = try std.fs.path.join(alloc, &.{ dir, "design.v" });
        const vvp_path = try std.fs.path.join(alloc, &.{ dir, "design.vvp" });
        // 1. compile the design for the simulator...
        const compiled = std.process.run(alloc, io, .{
            .argv = &.{ "iverilog", "-g2012", "-o", vvp_path, v_path },
        }) catch |err| return if (err == error.FileNotFound) error.NoSimulator else err;
        if (compiled.term != .exited or compiled.term.exited != 0) {
            std.debug.print("iverilog failed:\n{s}\n", .{compiled.stderr});
            return error.VerilogError;
        }
        // 2. ...and run it. -n: stop at $finish instead of asking what to do.
        // A design can run forever (a bench that never reaches $finish, a
        // loop of gates that never settles), so give it a minute; run() stops
        // the simulator when the time is up.
        const minute: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(60), .clock = .awake } };
        const ran = std.process.run(alloc, io, .{
            .argv = &.{ "vvp", "-n", vvp_path },
            .cwd = .{ .path = dir },
            .timeout = minute.toDeadline(io),
        }) catch |err| {
            if (err == error.Timeout) std.debug.print("the simulation was still running after a minute: does it reach $finish?\n", .{});
            return err;
        };
        if (ran.term != .exited or ran.term.exited != 0) {
            std.debug.print("vvp failed:\n{s}\n{s}\n", .{ ran.stdout, ran.stderr });
            return error.SimulationFailed;
        }
        // Icarus announces "$finish called at ..." on stdout: leave that line out.
        var kept: std.ArrayList(u8) = .empty;
        var lines = std.mem.splitScalar(u8, ran.stdout, '\n');
        while (lines.next()) |line| {
            if (std.mem.indexOf(u8, line, "$finish called") != null) continue;
            try kept.appendSlice(alloc, line);
            if (lines.peek() != null) try kept.append(alloc, '\n');
        }
        return gpa.dupe(u8, kept.items);
    }

    /// simulate(), for a test: skips the test when there is no simulator.
    fn simulateOrSkip(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
        return simulate(gpa, source) catch |err| return if (err == error.NoSimulator) error.SkipZigTest else err;
    }
    const Cond = enum(u4) { eq, ne, cs, cc, mi, pl, vs, vc, hi, ls, ge, lt, gt, le, al };
    const Op = enum(u4) { @"and", eor, sub, rsb, add, adc, sbc, rsc, tst, teq, cmp, cmn, orr, mov, bic, mvn };
    const Shift = enum(u2) { lsl, lsr, asr, ror };
    const SP: u4 = 13;
    const LR: u4 = 14;
    const PC: u4 = 15;

    /// The 12-bit operand for the constant `value`: rotate in bits 11..8,
    /// imm8 in bits 7..0. null if no rotation works. imm8 rotated RIGHT by
    /// 2 * rotate gives the value, so the value rotated LEFT by that much is
    /// imm8: try each rotate from 0 up, and take the first that fits in 8 bits.
    fn encodeImm(value: u32) ?u12 {
        for (0..16) |rotate| {
            const imm8 = std.math.rotl(u32, value, 2 * rotate);
            if (imm8 <= 0xff) return @intCast((rotate << 8) | imm8);
        }
        return null;
    }

    /// The constant that a 12-bit immediate operand stands for.
    fn decodeImm(operand: u12) u32 {
        const rotate: u32 = operand >> 8;
        const imm8: u32 = operand & 0xff;
        return std.math.rotr(u32, imm8, 2 * rotate);
    }

    /// Operand 2 for "Rm, shifted by a constant amount".
    fn shiftedReg(rm: u4, kind: Shift, amount: u5) u12 {
        return @as(u12, amount) << 7 | @as(u12, @intFromEnum(kind)) << 5 | rm;
    }

    /// Operand 2 for "Rm, shifted by the amount in Rs": bit 4 is set, and Rs
    /// sits where the top of the amount was.
    fn shiftedByReg(rm: u4, kind: Shift, rs: u4) u12 {
        return @as(u12, rs) << 8 | @as(u12, @intFromEnum(kind)) << 5 | 1 << 4 | rm;
    }

    /// A data-processing instruction. `imm` is the I bit.
    fn dataProc(cond: Cond, op: Op, s: bool, rd: u4, rn: u4, imm: bool, operand2: u12) u32 {
        return @as(u32, @intFromEnum(cond)) << 28 |
            @as(u32, @intFromBool(imm)) << 25 |
            @as(u32, @intFromEnum(op)) << 21 |
            @as(u32, @intFromBool(s)) << 20 |
            @as(u32, rn) << 16 |
            @as(u32, rd) << 12 |
            operand2;
    }

    /// rd = rm * rs.
    fn mulInsn(cond: Cond, s: bool, rd: u4, rm: u4, rs: u4) u32 {
        return @as(u32, @intFromEnum(cond)) << 28 | @as(u32, @intFromBool(s)) << 20 |
            @as(u32, rd) << 16 | @as(u32, rs) << 8 | 0b1001 << 4 | rm;
    }

    const Mem = struct {
        load: bool,
        byte: bool = false,
        rd: u4,
        rn: u4,
        /// P: true for [rn, #offset], false for [rn], #offset
        pre: bool = true,
        /// W: the ! in [rn, #offset]!
        writeback: bool = false,
    };

    fn memBits(cond: Cond, m: Mem, up: bool) u32 {
        return @as(u32, @intFromEnum(cond)) << 28 | 0b01 << 26 |
            @as(u32, @intFromBool(m.pre)) << 24 | @as(u32, @intFromBool(up)) << 23 |
            @as(u32, @intFromBool(m.byte)) << 22 | @as(u32, @intFromBool(m.writeback)) << 21 |
            @as(u32, @intFromBool(m.load)) << 20 | @as(u32, m.rn) << 16 | @as(u32, m.rd) << 12;
    }

    /// A load or store with a constant offset, from -4095 to 4095. The
    /// instruction holds the offset's SIZE in 12 bits, and its sign as the U
    /// bit: up for an offset of zero or more.
    fn memImm(cond: Cond, m: Mem, offset: i32) u32 {
        const up = offset >= 0;
        const size: u32 = @abs(offset);
        std.debug.assert(size < 4096);
        return memBits(cond, m, up) | size;
    }

    /// A load or store whose offset is a (shifted) register: the I bit, and
    /// the same layout as operand 2 of a data-processing instruction.
    fn memReg(cond: Cond, m: Mem, up: bool, operand: u12) u32 {
        return memBits(cond, m, up) | 1 << 25 | @as(u32, operand);
    }

    /// A branch from the instruction at address `from` to address `to`. The
    /// offset counts words, from 8 bytes past the branch, and is stored in
    /// 24 bits (two's complement when it is negative).
    fn branch(cond: Cond, link: bool, from: u32, to: u32) u32 {
        const bytes: i32 = @bitCast(to -% (from +% 8));
        const words: u32 = @bitCast(@divExact(bytes, 4));
        return @as(u32, @intFromEnum(cond)) << 28 | 0b101 << 25 | @as(u32, @intFromBool(link)) << 24 | (words & 0xffffff);
    }

    /// A system call.
    fn swiInsn(cond: Cond, number: u24) u32 {
        return @as(u32, @intFromEnum(cond)) << 28 | 0b1111 << 24 | @as(u32, number);
    }
    const Flags = struct { n: bool = false, z: bool = false, c: bool = false, v: bool = false };

    const Sum = struct { value: u32, carry: bool, overflow: bool };

    /// a + b + carry_in, with the two flags only an adder can know.
    fn addWithCarry(a: u32, b: u32, carry_in: bool) Sum {
        const wide = @as(u64, a) + @as(u64, b) + @intFromBool(carry_in);
        const value: u32 = @truncate(wide);
        return .{
            .value = value,
            // did the true sum need a 33rd bit?
            .carry = wide >> 32 != 0,
            // does the result's sign differ from a's AND from b's?
            .overflow = ((a ^ value) & (b ^ value)) >> 31 != 0,
        };
    }

    /// Does an instruction with this condition run, given the flags?
    fn condPasses(cond: Cond, f: Flags) bool {
        return switch (cond) {
            .eq => f.z,
            .ne => !f.z,
            .cs => f.c,
            .cc => !f.c,
            .mi => f.n,
            .pl => !f.n,
            .vs => f.v,
            .vc => !f.v,
            .hi => f.c and !f.z,
            .ls => !f.c or f.z,
            .ge => f.n == f.v,
            .lt => f.n != f.v,
            .gt => !f.z and f.n == f.v,
            .le => f.z or f.n != f.v,
            .al => true,
        };
    }

    const Shifted = struct { value: u32, carry: bool };

    /// The barrel shifter, for any amount from 0 to 255. The carry out is
    /// the last bit that fell off the end. An amount of 0 changes nothing,
    /// not even the carry.
    fn barrelShift(kind: Shift, value: u32, amount: u32, carry_in: bool) Shifted {
        if (amount == 0) return .{ .value = value, .carry = carry_in };
        const sign = value >> 31 != 0;
        switch (kind) {
            .lsl => {
                if (amount > 32) return .{ .value = 0, .carry = false };
                // the last bit out is bit (32 - amount)
                const carry = (value >> @intCast(32 - amount)) & 1 != 0;
                return .{ .value = if (amount == 32) 0 else value << @intCast(amount), .carry = carry };
            },
            .lsr => {
                if (amount > 32) return .{ .value = 0, .carry = false };
                // the last bit out is bit (amount - 1)
                const carry = (value >> @intCast(amount - 1)) & 1 != 0;
                return .{ .value = if (amount == 32) 0 else value >> @intCast(amount), .carry = carry };
            },
            .asr => {
                // an ARITHMETIC shift right copies the sign bit in from the left,
                // so that -8 asr 1 is -4. Past 31 places, only sign bits are left.
                if (amount >= 32) return .{ .value = if (sign) 0xffffffff else 0, .carry = sign };
                const signed: i32 = @bitCast(value);
                return .{ .value = @bitCast(signed >> @intCast(amount)), .carry = (value >> @intCast(amount - 1)) & 1 != 0 };
            },
            .ror => {
                // a ROTATE puts the bits that fall off back in at the top
                const out = std.math.rotr(u32, value, amount % 32);
                return .{ .value = out, .carry = out >> 31 != 0 };
            },
        }
    }

    /// How the 5-bit shift amount of an instruction is meant (215's
    /// shiftAmount(), backwards): for lsr and asr, 0 means 32. And `ror #0`
    /// is a different shift altogether, "rotate right extended": one place,
    /// through the carry flag, which makes a 33-bit rotation.
    fn shiftByImmediate(kind: Shift, value: u32, amount: u5, carry_in: bool) Shifted {
        return switch (kind) {
            .lsl => barrelShift(.lsl, value, amount, carry_in),
            .lsr, .asr => barrelShift(kind, value, if (amount == 0) 32 else amount, carry_in),
            .ror => if (amount == 0)
                .{ .value = @as(u32, @intFromBool(carry_in)) << 31 | value >> 1, .carry = value & 1 != 0 }
            else
                barrelShift(.ror, value, amount, carry_in),
        };
    }

    const AluResult = struct {
        value: u32,
        /// The flags, if the instruction has its S bit.
        flags: Flags,
        /// false for tst, teq, cmp, cmn: they only set flags.
        writes: bool,
    };

    /// One data-processing operation: a <op> b. `flags` are the flags before,
    /// and `shifter_carry` is the carry out of the barrel shifter that made b.
    fn alu(op: Op, a: u32, b: u32, flags: Flags, shifter_carry: bool) AluResult {
        const sum: ?Sum = switch (op) {
            .add, .cmn => addWithCarry(a, b, false),
            .adc => addWithCarry(a, b, flags.c),
            .sub, .cmp => addWithCarry(a, ~b, true),
            .sbc => addWithCarry(a, ~b, flags.c),
            .rsb => addWithCarry(b, ~a, true), // "reverse subtract": b - a
            .rsc => addWithCarry(b, ~a, flags.c),
            else => null,
        };
        const writes = switch (op) {
            .tst, .teq, .cmp, .cmn => false,
            else => true,
        };
        if (sum) |s| {
            return .{ .value = s.value, .writes = writes, .flags = .{ .n = s.value >> 31 != 0, .z = s.value == 0, .c = s.carry, .v = s.overflow } };
        }
        const value = switch (op) {
            .@"and", .tst => a & b,
            .eor, .teq => a ^ b,
            .orr => a | b,
            .mov => b,
            .bic => a & ~b, // "bit clear"
            .mvn => ~b,
            else => unreachable,
        };
        // A logical operation: N and Z from the result, C from the shifter, V untouched.
        return .{ .value = value, .writes = writes, .flags = .{ .n = value >> 31 != 0, .z = value == 0, .c = shifter_carry, .v = flags.v } };
    }
    /// The addresses of labels. Filled in by the caller (216 does it from the
    /// labels in a file).
    /// Where a name was used: the address of the word that used it, and
    /// whether that word IS the name's address (a `.word`, or a constant in
    /// the literal pool) or an instruction that reaches it relative to pc.
    const SymbolUse = struct { name: []const u8, site: u32, absolute: bool };

    const Symbols = struct {
        map: std.StringHashMapUnmanaged(u32) = .empty,
        /// After error.UndefinedSymbol: the name that wasn't found.
        missing: []const u8 = "",
        /// Only the assembler of an *object file* sets this (229). Then every
        /// lookup is written down, with `site` and `absolute`, which say
        /// what is being assembled; and a name nobody has defined is no
        /// error. It reads as 0, for the linker to fill in later.
        uses: ?*std.ArrayList(SymbolUse) = null,
        uses_alloc: std.mem.Allocator = undefined,
        site: u32 = 0,
        absolute: bool = false,

        fn get(sy: *Symbols, name: []const u8) !u32 {
            if (sy.uses) |uses| {
                try uses.append(sy.uses_alloc, .{ .name = name, .site = sy.site, .absolute = sy.absolute });
                return sy.map.get(name) orelse 0;
            }
            return sy.map.get(name) orelse {
                sy.missing = name;
                return error.UndefinedSymbol;
            };
        }
    };

    fn parseReg(name: []const u8) ?u4 {
        const named = [_]struct { []const u8, u4 }{ .{ "sp", 13 }, .{ "lr", 14 }, .{ "pc", 15 }, .{ "fp", 11 }, .{ "ip", 12 } };
        for (named) |entry| {
            if (std.mem.eql(u8, name, entry[0])) return entry[1];
        }
        if (name.len < 2 or name[0] != 'r') return null;
        return std.fmt.parseInt(u4, name[1..], 10) catch null;
    }

    /// Reads operands, left to right.
    const Scanner = struct {
        text: []const u8,
        at: usize = 0,

        /// The next character that isn't a space (0 at the end), not consumed.
        fn peek(sc: *Scanner) u8 {
            while (sc.at < sc.text.len and (sc.text[sc.at] == ' ' or sc.text[sc.at] == '\t')) sc.at += 1;
            return if (sc.at < sc.text.len) sc.text[sc.at] else 0;
        }

        /// Consumes `c` if it is next.
        fn eat(sc: *Scanner, c: u8) bool {
            if (sc.peek() != c) return false;
            sc.at += 1;
            return true;
        }

        fn need(sc: *Scanner, c: u8) !void {
            if (!sc.eat(c)) return error.BadOperand;
        }

        fn done(sc: *Scanner) bool {
            return sc.peek() == 0;
        }

        /// A run of letters, digits, '_', '.' and '$': a name or a number.
        fn word(sc: *Scanner) []const u8 {
            _ = sc.peek();
            const start = sc.at;
            while (sc.at < sc.text.len) : (sc.at += 1) {
                const c = sc.text[sc.at];
                if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '.' and c != '$') break;
            }
            return sc.text[start..sc.at];
        }

        fn reg(sc: *Scanner) !u4 {
            return parseReg(sc.word()) orelse error.BadRegister;
        }

        /// 12, -12, 0x1f, or a character like 'a'. Returned as 32 bits.
        fn number(sc: *Scanner) !u32 {
            if (sc.eat('\'')) {
                if (sc.at + 1 >= sc.text.len or sc.text[sc.at + 1] != '\'') return error.BadNumber;
                sc.at += 2;
                return sc.text[sc.at - 2];
            }
            const negative = sc.eat('-');
            const v = std.fmt.parseInt(u32, sc.word(), 0) catch return error.BadNumber;
            return if (negative) 0 -% v else v;
        }

        /// A number, or a symbol's address.
        fn value(sc: *Scanner, syms: *Symbols) !u32 {
            const c = sc.peek();
            if (std.ascii.isDigit(c) or c == '-' or c == '\'') return sc.number();
            const name = sc.word();
            if (name.len == 0) return error.BadOperand;
            return syms.get(name);
        }
    };

    const Kind = union(enum) {
        data: Op,
        mul,
        mem: struct { load: bool, byte: bool },
        branch: struct { link: bool },
        swi,
    };

    const Mnemonic = struct { kind: Kind, s: bool = false, cond: Cond = .al };

    const bases = [_]struct { []const u8, Kind }{
        .{ "and", .{ .data = .@"and" } },
        .{ "eor", .{ .data = .eor } },
        .{ "sub", .{ .data = .sub } },
        .{ "rsb", .{ .data = .rsb } },
        .{ "add", .{ .data = .add } },
        .{ "adc", .{ .data = .adc } },
        .{ "sbc", .{ .data = .sbc } },
        .{ "rsc", .{ .data = .rsc } },
        .{ "tst", .{ .data = .tst } },
        .{ "teq", .{ .data = .teq } },
        .{ "cmp", .{ .data = .cmp } },
        .{ "cmn", .{ .data = .cmn } },
        .{ "orr", .{ .data = .orr } },
        .{ "mov", .{ .data = .mov } },
        .{ "bic", .{ .data = .bic } },
        .{ "mvn", .{ .data = .mvn } },
        .{ "mul", .mul },
        .{ "ldrb", .{ .mem = .{ .load = true, .byte = true } } },
        .{ "strb", .{ .mem = .{ .load = false, .byte = true } } },
        .{ "ldr", .{ .mem = .{ .load = true, .byte = false } } },
        .{ "str", .{ .mem = .{ .load = false, .byte = false } } },
        .{ "bl", .{ .branch = .{ .link = true } } },
        .{ "b", .{ .branch = .{ .link = false } } },
        .{ "swi", .swi },
        .{ "svc", .swi }, // the modern name
    };

    fn parseCond(text: []const u8) ?Cond {
        if (std.mem.eql(u8, text, "hs")) return .cs; // "higher or same": another name for carry set
        if (std.mem.eql(u8, text, "lo")) return .cc;
        return std.meta.stringToEnum(Cond, text);
    }

    /// base name, then an optional "s", then an optional condition.
    fn parseMnemonic(text: []const u8) ?Mnemonic {
        for (bases) |base| {
            if (!std.mem.startsWith(u8, text, base[0])) continue;
            var m: Mnemonic = .{ .kind = base[1] };
            var rest = text[base[0].len..];
            // Only data-processing instructions and mul can set the flags.
            const may_set_flags = m.kind == .data or m.kind == .mul;
            if (may_set_flags and rest.len > 0 and rest[0] == 's') {
                m.s = true;
                rest = rest[1..];
            }
            if (rest.len > 0) {
                // Whatever is left must be a condition. If it isn't, this
                // base name was the wrong guess: try the next one.
                m.cond = parseCond(rest) orelse continue;
            }
            return m;
        }
        return null;
    }

    /// How a constant shift amount is stored in 5 bits. lsl goes from 0 to 31.
    /// The others go from 1 to 32 (a shift right by 0 would do nothing, so the
    /// encoding 0 is reused to mean 32); ror stops at 31.
    fn shiftAmount(kind: Shift, n: u32) !u5 {
        const max: u32 = switch (kind) {
            .lsl, .ror => 31,
            .lsr, .asr => 32,
        };
        if (n > max or (n == 0 and kind != .lsl)) return error.BadShift;
        return @truncate(n);
    }

    const Operand2 = struct { imm: bool, bits: u12 };

    /// After the register rm: nothing, or ", lsl #n", or ", lsl rs".
    fn parseShift(sc: *Scanner, rm: u4) !u12 {
        if (!sc.eat(',')) return shiftedReg(rm, .lsl, 0); // a plain register is "shifted left by 0"
        const kind = std.meta.stringToEnum(Shift, sc.word()) orelse return error.BadShift;
        if (sc.eat('#')) return shiftedReg(rm, kind, try shiftAmount(kind, try sc.number()));
        return shiftedByReg(rm, kind, try sc.reg());
    }

    fn parseOperand2(sc: *Scanner) !Operand2 {
        if (sc.eat('#')) {
            const v = try sc.number();
            return .{ .imm = true, .bits = encodeImm(v) orelse return error.ImmediateDoesNotFit };
        }
        return .{ .imm = false, .bits = try parseShift(sc, try sc.reg()) };
    }

    fn encodeData(sc: *Scanner, m: Mnemonic, op: Op) !u32 {
        switch (op) {
            .mov, .mvn => {
                const rd = try sc.reg();
                try sc.need(',');
                const op2 = try parseOperand2(sc);
                return dataProc(m.cond, op, m.s, rd, 0, op2.imm, op2.bits);
            },
            .tst, .teq, .cmp, .cmn => {
                const rn = try sc.reg();
                try sc.need(',');
                const op2 = try parseOperand2(sc);
                return dataProc(m.cond, op, true, 0, rn, op2.imm, op2.bits);
            },
            else => {
                const rd = try sc.reg();
                try sc.need(',');
                const rn = try sc.reg();
                try sc.need(',');
                const op2 = try parseOperand2(sc);
                return dataProc(m.cond, op, m.s, rd, rn, op2.imm, op2.bits);
            },
        }
    }

    /// The offset part of an address: #n, or rm, -rm, rm with a shift.
    const Offset = union(enum) {
        imm: i32,
        reg: struct { up: bool, bits: u12 },
    };

    fn parseOffset(sc: *Scanner) !Offset {
        if (sc.eat('#')) return .{ .imm = @bitCast(try sc.number()) };
        const up = !sc.eat('-');
        return .{ .reg = .{ .up = up, .bits = try parseShift(sc, try sc.reg()) } };
    }

    fn encodeOffset(cond: Cond, m: Mem, offset: Offset) !u32 {
        switch (offset) {
            .imm => |n| {
                if (n < -4095 or n > 4095) return error.OffsetTooFar;
                return memImm(cond, m, n);
            },
            .reg => |r| return memReg(cond, m, r.up, r.bits),
        }
    }

    fn encodeMem(sc: *Scanner, cond: Cond, load: bool, byte: bool, addr: u32, syms: *Symbols) !u32 {
        var m: Mem = .{ .load = load, .byte = byte, .rd = try sc.reg(), .rn = 0 };
        try sc.need(',');
        if (!sc.eat('[')) {
            // A label: the word stored there. Its address is written as a
            // distance from pc, which reads as this instruction's address + 8.
            const target = try sc.value(syms);
            m.rn = PC;
            return encodeOffset(cond, m, .{ .imm = @bitCast(target -% (addr +% 8)) });
        }
        m.rn = try sc.reg();
        if (sc.eat(']')) {
            if (!sc.eat(',')) return memImm(cond, m, 0); // [rn]
            // [rn], offset: use rn as it is, then add the offset to it
            m.pre = false;
            return encodeOffset(cond, m, try parseOffset(sc));
        }
        // [rn, offset] or [rn, offset]!
        try sc.need(',');
        const offset = try parseOffset(sc);
        try sc.need(']');
        m.writeback = sc.eat('!');
        return encodeOffset(cond, m, offset);
    }

    /// Assembles one instruction, which will live at address `addr`.
    fn encodeLine(line: []const u8, addr: u32, syms: *Symbols) !u32 {
        var sc: Scanner = .{ .text = line };
        const m = parseMnemonic(sc.word()) orelse return error.UnknownMnemonic;
        const encoded = switch (m.kind) {
            .data => |op| try encodeData(&sc, m, op),
            .mul => blk: {
                const rd = try sc.reg();
                try sc.need(',');
                const rm = try sc.reg();
                try sc.need(',');
                break :blk mulInsn(m.cond, m.s, rd, rm, try sc.reg());
            },
            .mem => |k| try encodeMem(&sc, m.cond, k.load, k.byte, addr, syms),
            .branch => |k| branch(m.cond, k.link, addr, try sc.value(syms)),
            .swi => blk: {
                _ = sc.eat('#');
                const n = try sc.number();
                if (n > 0xffffff) return error.BadNumber;
                break :blk swiInsn(m.cond, @intCast(n));
            },
        };
        if (!sc.done()) return error.BadOperand;
        return encoded;
    }
    /// The line without its comment: from `@` or `//` to the end, unless it
    /// is inside quotes.
    fn stripComment(line: []const u8) []const u8 {
        var quote: u8 = 0;
        var i: usize = 0;
        while (i < line.len) : (i += 1) {
            const c = line[i];
            if (quote != 0) {
                if (c == '\\') i += 1 else if (c == quote) quote = 0;
            } else if (c == '"' or c == '\'') {
                quote = c;
            } else if (c == '@' or (c == '/' and i + 1 < line.len and line[i + 1] == '/')) {
                return line[0..i];
            }
        }
        return line;
    }

    const Labelled = struct { name: []const u8, rest: []const u8 };

    /// If the text starts with "name:", the name and what follows it.
    fn takeLabel(text: []const u8) ?Labelled {
        var sc: Scanner = .{ .text = text };
        const name = sc.word();
        if (name.len == 0 or sc.at >= text.len or text[sc.at] != ':') return null;
        return .{ .name = name, .rest = std.mem.trim(u8, text[sc.at + 1 ..], " \t") };
    }

    /// The lines of a file, without comments or surrounding spaces.
    const Lines = struct {
        it: std.mem.SplitIterator(u8, .scalar),
        number: usize = 0,

        fn init(source: []const u8) Lines {
            return .{ .it = std.mem.splitScalar(u8, source, '\n') };
        }

        fn next(l: *Lines) ?[]const u8 {
            const line = l.it.next() orelse return null;
            l.number += 1;
            return std.mem.trim(u8, stripComment(line), " \t\r");
        }
    };

    const Directive = enum { word, byte, ascii, asciz, p2align, balign, space, equ, ltorg, ignored };

    fn parseDirective(name: []const u8) ?Directive {
        const table = [_]struct { []const u8, Directive }{
            .{ ".word", .word },
            .{ ".long", .word },
            .{ ".byte", .byte },
            .{ ".ascii", .ascii },
            .{ ".asciz", .asciz },
            .{ ".string", .asciz },
            .{ ".align", .p2align },
            .{ ".balign", .balign },
            .{ ".space", .space },
            .{ ".skip", .space },
            .{ ".equ", .equ },
            .{ ".set", .equ },
            .{ ".ltorg", .ltorg },
            .{ ".pool", .ltorg },
            .{ ".global", .ignored },
            .{ ".globl", .ignored },
            .{ ".text", .ignored },
            .{ ".data", .ignored },
            .{ ".section", .ignored },
            .{ ".type", .ignored },
        };
        for (table) |entry| {
            if (std.mem.eql(u8, name, entry[0])) return entry[1];
        }
        return null;
    }

    /// `addr`, moved up to the next multiple of `to` (a power of two).
    fn alignUp(addr: u32, to: u32) u32 {
        return (addr + to - 1) & ~(to - 1);
    }

    /// How many comma-separated things follow. (The comma in ',' is a
    /// character, not a separator.)
    fn countItems(sc: *Scanner) u32 {
        const rest = sc.text[sc.at..];
        var count: u32 = 1;
        for (rest, 0..) |c, i| {
            const quoted = i > 0 and i + 1 < rest.len and rest[i - 1] == '\'' and rest[i + 1] == '\'';
            if (c == ',' and !quoted) count += 1;
        }
        return count;
    }

    /// The bytes of a quoted string, with \n, \t, \r, \0, \\ and \" decoded.
    fn parseString(alloc: std.mem.Allocator, sc: *Scanner) ![]u8 {
        try sc.need('"');
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        while (sc.at < sc.text.len and sc.text[sc.at] != '"') : (sc.at += 1) {
            var c = sc.text[sc.at];
            if (c == '\\') {
                sc.at += 1;
                if (sc.at >= sc.text.len) return error.BadString;
                c = switch (sc.text[sc.at]) {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    '0' => 0,
                    '\\', '"' => sc.text[sc.at],
                    else => return error.BadString,
                };
            }
            try out.append(alloc, c);
        }
        if (sc.at >= sc.text.len) return error.BadString;
        sc.at += 1;
        return out.toOwnedSlice(alloc);
    }

    const Literal = struct { head: []const u8, expr: []const u8 };

    /// If the statement is a wish, "ldr r0, =something": the part before the
    /// `=` and the something.
    fn takeLiteral(text: []const u8) ?Literal {
        const comma = std.mem.indexOfScalar(u8, text, ',') orelse return null;
        const after = std.mem.trimStart(u8, text[comma + 1 ..], " \t");
        if (after.len == 0 or after[0] != '=') return null;
        return .{ .head = text[0 .. comma + 1], .expr = after[1..] };
    }

    /// What pass 1 learns.
    const Layout = struct {
        syms: Symbols = .{},
        /// The address of each literal-pool word, in the order the wishes
        /// appear in the file.
        literals: std.ArrayList(u32) = .empty,
        end: u32 = 0,

        fn deinit(lay: *Layout, alloc: std.mem.Allocator) void {
            lay.syms.map.deinit(alloc);
            lay.literals.deinit(alloc);
        }
    };

    /// Pass 1: where is everything? `line` follows along, for error messages.
    fn layout(alloc: std.mem.Allocator, source: []const u8, base: u32, line: *usize) !Layout {
        var lay: Layout = .{};
        errdefer lay.deinit(alloc);
        var addr = base;
        var waiting: u32 = 0; // wishes since the last pool
        var lines = Lines.init(source);
        while (lines.next()) |full| {
            line.* = lines.number;
            var text = full;
            while (takeLabel(text)) |l| {
                if (lay.syms.map.contains(l.name)) return error.DuplicateLabel;
                try lay.syms.map.put(alloc, l.name, addr);
                text = l.rest;
            }
            if (text.len == 0) continue;
            var sc: Scanner = .{ .text = text };
            const first = sc.word();
            if (first.len == 0 or first[0] != '.') {
                // an instruction
                if (takeLiteral(text) != null) waiting += 1;
                addr += 4;
                continue;
            }
            switch (parseDirective(first) orelse return error.UnknownDirective) {
                .word => addr += 4 * countItems(&sc),
                .byte => addr += countItems(&sc),
                .ascii, .asciz => |d| {
                    const bytes = try parseString(alloc, &sc);
                    defer alloc.free(bytes);
                    addr += @intCast(bytes.len + @intFromBool(d == .asciz));
                },
                .p2align => addr = alignUp(addr, @as(u32, 1) << @intCast(if (sc.done()) 2 else try sc.number())),
                .balign => addr = alignUp(addr, try sc.number()),
                .space => addr += try sc.number(),
                .equ => {
                    const name = sc.word();
                    try sc.need(',');
                    try lay.syms.map.put(alloc, name, try sc.number());
                },
                .ltorg => {
                    addr = try placePool(alloc, &lay, addr, waiting);
                    waiting = 0;
                },
                .ignored => {},
            }
        }
        lay.end = try placePool(alloc, &lay, addr, waiting);
        return lay;
    }

    /// Gives each of the `waiting` wishes a word, starting at the next
    /// multiple of 4 from addr. Returns the address after the pool.
    fn placePool(alloc: std.mem.Allocator, lay: *Layout, addr: u32, waiting: u32) !u32 {
        if (waiting == 0) return addr;
        var at = alignUp(addr, 4);
        for (0..waiting) |_| {
            try lay.literals.append(alloc, at);
            at += 4;
        }
        return at;
    }

    /// An assembled program: its bytes, and where its labels ended up.
    const Program = struct {
        code: []u8,
        base: u32,
        syms: Symbols,

        fn deinit(p: *Program, alloc: std.mem.Allocator) void {
            alloc.free(p.code);
            p.syms.map.deinit(alloc);
        }

        fn word(p: *const Program, addr: u32) u32 {
            return std.mem.readInt(u32, p.code[addr - p.base ..][0..4], .little);
        }
    };

    fn appendWord(alloc: std.mem.Allocator, out: *std.ArrayList(u8), value: u32) !void {
        // ARM here is little-endian: the least significant byte comes first.
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, value, .little);
        try out.appendSlice(alloc, &bytes);
    }

    fn padTo(alloc: std.mem.Allocator, out: *std.ArrayList(u8), size: usize) !void {
        while (out.items.len < size) try out.append(alloc, 0);
    }

    /// Assembles `source` to run at address `base`. If it fails and
    /// `err_line` isn't null, the line number of the mistake is put there.
    fn assemble(alloc: std.mem.Allocator, source: []const u8, base: u32, err_line: ?*usize) !Program {
        return assembleNoting(alloc, source, base, err_line, null);
    }

    /// assemble(), for a file that is only part of a program (229): with a
    /// list in `uses`, every use of a name is added to it, and names that
    /// aren't defined in this file are let through.
    fn assembleNoting(alloc: std.mem.Allocator, source: []const u8, base: u32, err_line: ?*usize, uses: ?*std.ArrayList(SymbolUse)) !Program {
        var line: usize = 0;
        defer if (err_line) |e| {
            e.* = line;
        };
        var lay = try layout(alloc, source, base, &line);
        defer lay.literals.deinit(alloc);
        errdefer lay.syms.map.deinit(alloc);
        lay.syms.uses = uses;
        lay.syms.uses_alloc = alloc;

        // Pass 2: the bytes. The address of the next byte is base + out.items.len.
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var wishes: std.ArrayList([]const u8) = .empty; // what each pool word should hold
        defer wishes.deinit(alloc);
        var granted: usize = 0; // pool words written so far
        var lines = Lines.init(source);
        while (lines.next()) |full| {
            line = lines.number;
            var text = full;
            while (takeLabel(text)) |l| text = l.rest;
            if (text.len == 0) continue;
            var sc: Scanner = .{ .text = text };
            const first = sc.word();
            const addr: u32 = base + @as(u32, @intCast(out.items.len));
            lay.syms.site = addr;
            lay.syms.absolute = false;
            if (first.len == 0 or first[0] != '.') {
                if (takeLiteral(text)) |lit| {
                    // "ldr r0, =x" becomes "ldr r0, <address of its pool word>",
                    // which 215 encodes as a pc-relative load.
                    const pool_word = lay.literals.items[wishes.items.len];
                    try wishes.append(alloc, lit.expr);
                    var buf: [128]u8 = undefined;
                    const rewritten = std.fmt.bufPrint(&buf, "{s} {d}", .{ lit.head, pool_word }) catch return error.LineTooLong;
                    try appendWord(alloc, &out, try encodeLine(rewritten, addr, &lay.syms));
                } else {
                    try appendWord(alloc, &out, try encodeLine(text, addr, &lay.syms));
                }
                continue;
            }
            switch (parseDirective(first).?) {
                .word => while (true) {
                    lay.syms.site = base + @as(u32, @intCast(out.items.len));
                    lay.syms.absolute = true;
                    try appendWord(alloc, &out, try sc.value(&lay.syms));
                    if (!sc.eat(',')) break;
                },
                .byte => while (true) {
                    try out.append(alloc, @truncate(try sc.number()));
                    if (!sc.eat(',')) break;
                },
                .ascii, .asciz => |d| {
                    const bytes = try parseString(alloc, &sc);
                    defer alloc.free(bytes);
                    try out.appendSlice(alloc, bytes);
                    if (d == .asciz) try out.append(alloc, 0);
                },
                .p2align => try padTo(alloc, &out, alignUp(addr, @as(u32, 1) << @intCast(if (sc.done()) 2 else try sc.number())) - base),
                .balign => try padTo(alloc, &out, alignUp(addr, try sc.number()) - base),
                .space => try padTo(alloc, &out, out.items.len + try sc.number()),
                .ltorg => granted = try writePool(alloc, &out, base, &lay, wishes.items, granted),
                .equ, .ignored => continue,
            }
            if (!sc.done()) return error.BadOperand;
        }
        _ = try writePool(alloc, &out, base, &lay, wishes.items, granted);
        std.debug.assert(base + out.items.len == lay.end); // the two passes must agree
        return .{ .code = try out.toOwnedSlice(alloc), .base = base, .syms = lay.syms };
    }

    /// Writes the pool words for the wishes not granted yet. Returns how
    /// many have been granted now.
    fn writePool(alloc: std.mem.Allocator, out: *std.ArrayList(u8), base: u32, lay: *Layout, wishes: []const []const u8, granted: usize) !usize {
        for (wishes[granted..], granted..) |expr, k| {
            try padTo(alloc, out, lay.literals.items[k] - base);
            var sc: Scanner = .{ .text = expr };
            lay.syms.site = lay.literals.items[k];
            lay.syms.absolute = true;
            try appendWord(alloc, out, try sc.value(&lay.syms));
            if (!sc.done()) return error.BadOperand;
        }
        return wishes.len;
    }
    const Access = enum { read, write, execute };
    const Fault = struct { addr: u32, access: Access };

    /// What happened in one step, when it wasn't just "an instruction ran".
    const Event = union(enum) {
        ok,
        /// A `swi` instruction: a request to whoever is in charge.
        swi: u24,
        /// A word that is no instruction we know. Its address is still in pc.
        undefined: u32,
        /// Memory said no. pc still points at the instruction.
        fault: Fault,
    };

    fn bit(insn: u32, comptime n: u5) bool {
        return (insn >> n) & 1 != 0;
    }

    fn field(insn: u32, comptime low: u5) u4 {
        return @truncate(insn >> low);
    }

    const Cpu = struct {
        /// r[15] is the address of the instruction about to run.
        r: [16]u32 = @splat(0),
        flags: Flags = .{},

        /// A register's value as an instruction at address `pc` sees it.
        fn get(cpu: *const Cpu, n: u4, pc: u32) u32 {
            return if (n == PC) pc +% 8 else cpu.r[n];
        }

        /// Runs one instruction. `mem` is anything with
        ///     read(addr: u32, size: u3) !u32    and
        ///     write(addr: u32, size: u3, value: u32) !void
        /// where size is 1 (a byte) or 4 (a word).
        fn step(cpu: *Cpu, mem: anytype) Event {
            const pc = cpu.r[PC];
            const insn = mem.read(pc, 4) catch return .{ .fault = .{ .addr = pc, .access = .execute } };
            const cond = std.enums.fromInt(Cond, insn >> 28) orelse return .{ .undefined = insn };
            cpu.r[PC] = pc +% 4; // unless the instruction says otherwise
            if (!condPasses(cond, cpu.flags)) return .ok;

            const event: Event = if (field(insn, 24) == 0b1111)
                .{ .swi = @truncate(insn) }
            else if (insn >> 25 & 0b111 == 0b101)
                cpu.branchInsn(insn, pc)
            else if (insn & 0x0fc000f0 == 0x00000090)
                cpu.multiply(insn, pc)
            else switch (insn >> 26 & 0b11) {
                0b00 => cpu.dataProcessing(insn, pc),
                0b01 => cpu.loadStore(insn, pc, mem),
                else => .{ .undefined = insn },
            };
            if (event == .undefined or event == .fault) cpu.r[PC] = pc;
            return event;
        }

        fn branchInsn(cpu: *Cpu, insn: u32, pc: u32) Event {
            // bits 23..0 are a signed number of WORDS, counted from pc + 8
            const words: i24 = @bitCast(@as(u24, @truncate(insn)));
            const bytes: i32 = @as(i32, words) * 4;
            if (bit(insn, 24)) cpu.r[LR] = pc +% 4; // bl: where to come back to
            cpu.r[PC] = pc +% 8 +% @as(u32, @bitCast(bytes));
            return .ok;
        }

        fn multiply(cpu: *Cpu, insn: u32, pc: u32) Event {
            if (bit(insn, 21)) return .{ .undefined = insn }; // multiply-accumulate: not built
            const product = cpu.get(field(insn, 0), pc) *% cpu.get(field(insn, 8), pc);
            cpu.r[field(insn, 16)] = product;
            if (bit(insn, 20)) {
                cpu.flags.n = product >> 31 != 0;
                cpu.flags.z = product == 0;
            }
            return .ok;
        }

        fn dataProcessing(cpu: *Cpu, insn: u32, pc: u32) Event {
            const op: Op = @enumFromInt(field(insn, 21));
            const s = bit(insn, 20);
            var b: Shifted = undefined;
            if (bit(insn, 25)) {
                // a constant: 8 bits, anywhere. Its carry is its top bit, if it was rotated at all.
                const value = decodeImm(@truncate(insn));
                b = .{ .value = value, .carry = if (field(insn, 8) == 0) cpu.flags.c else value >> 31 != 0 };
            } else {
                const rm = cpu.get(field(insn, 0), pc);
                const kind: Shift = @enumFromInt(insn >> 5 & 0b11);
                if (bit(insn, 4)) {
                    // shifted by the low byte of register Rs
                    if (bit(insn, 7)) return .{ .undefined = insn };
                    b = barrelShift(kind, rm, cpu.get(field(insn, 8), pc) & 0xff, cpu.flags.c);
                } else {
                    b = shiftByImmediate(kind, rm, @truncate(insn >> 7), cpu.flags.c);
                }
            }
            const result = alu(op, cpu.get(field(insn, 16), pc), b.value, cpu.flags, b.carry);
            // cmp and friends exist only to set flags; without S they are other instructions
            if (!result.writes and !s) return .{ .undefined = insn };
            if (s) cpu.flags = result.flags;
            if (result.writes) cpu.r[field(insn, 12)] = result.value; // into r15, this is a jump
            return .ok;
        }

        fn loadStore(cpu: *Cpu, insn: u32, pc: u32, mem: anytype) Event {
            const pre = bit(insn, 24); // P
            const up = bit(insn, 23); // U
            const size: u3 = if (bit(insn, 22)) 1 else 4; // B
            const writeback = bit(insn, 21); // W
            const load = bit(insn, 20); // L
            const rn = field(insn, 16);
            const rd = field(insn, 12);

            var offset: u32 = insn & 0xfff;
            if (bit(insn, 25)) {
                // a register offset, shifted by a constant
                if (bit(insn, 4)) return .{ .undefined = insn };
                offset = shiftByImmediate(@enumFromInt(insn >> 5 & 0b11), cpu.get(field(insn, 0), pc), @truncate(insn >> 7), cpu.flags.c).value;
            }
            const base = cpu.get(rn, pc);
            const moved = if (up) base +% offset else base -% offset;
            // [rn, #n] uses the moved address. [rn], #n uses rn as it was.
            const addr = if (pre) moved else base;
            // rn itself changes for [rn], #n and for [rn, #n]!
            const updates_rn = !pre or writeback;

            if (load) {
                const value = mem.read(addr, size) catch return .{ .fault = .{ .addr = addr, .access = .read } };
                if (updates_rn) cpu.r[rn] = moved;
                cpu.r[rd] = value;
            } else {
                mem.write(addr, size, cpu.get(rd, pc)) catch return .{ .fault = .{ .addr = addr, .access = .write } };
                if (updates_rn) cpu.r[rn] = moved;
            }
            return .ok;
        }

        /// Steps until something other than .ok happens. null: `limit`
        /// instructions went by and nothing did.
        fn run(cpu: *Cpu, mem: anytype, limit: usize) ?Event {
            for (0..limit) |_| {
                const event = cpu.step(mem);
                if (event != .ok) return event;
            }
            return null;
        }
    };

    const uart_base: u32 = 0x10000000;

    /// The whole computer, so far: RAM from address 0, and a UART.
    const Board = struct {
        ram: []u8,
        alloc: std.mem.Allocator,
        /// Every byte the program has sent.
        uart_out: std.ArrayList(u8) = .empty,
        /// Bytes on their way to the program.
        uart_in: []const u8 = "",

        fn init(alloc: std.mem.Allocator, ram_size: usize) !Board {
            const ram = try alloc.alloc(u8, ram_size);
            @memset(ram, 0);
            return .{ .ram = ram, .alloc = alloc };
        }

        fn deinit(b: *Board) void {
            b.alloc.free(b.ram);
            b.uart_out.deinit(b.alloc);
        }

        /// Copies a program into RAM.
        fn load(b: *Board, addr: u32, bytes: []const u8) void {
            @memcpy(b.ram[addr..][0..bytes.len], bytes);
        }

        fn read(b: *Board, addr: u32, size: u3) !u32 {
            if (addr >= uart_base) {
                switch (addr - uart_base) {
                    // status: always ready to send (bit 0); bit 1 when input is waiting
                    4 => return 1 | @as(u32, @intFromBool(b.uart_in.len > 0)) << 1,
                    8 => {
                        if (b.uart_in.len == 0) return 0;
                        const byte = b.uart_in[0];
                        b.uart_in = b.uart_in[1..]; // reading the register takes the byte
                        return byte;
                    },
                    else => return error.NoDevice,
                }
            }
            if (size == 1) {
                if (addr >= b.ram.len) return error.NoDevice;
                return b.ram[addr];
            }
            // a word must sit at a multiple of 4
            if (addr % 4 != 0 or @as(usize, addr) + 4 > b.ram.len) return error.NoDevice;
            return std.mem.readInt(u32, b.ram[addr..][0..4], .little);
        }

        fn write(b: *Board, addr: u32, size: u3, value: u32) !void {
            if (addr == uart_base) return b.uart_out.append(b.alloc, @truncate(value));
            if (size == 1) {
                if (addr >= b.ram.len) return error.NoDevice;
                b.ram[addr] = @truncate(value);
                return;
            }
            if (addr % 4 != 0 or @as(usize, addr) + 4 > b.ram.len) return error.NoDevice;
            std.mem.writeInt(u32, b.ram[addr..][0..4], value, .little);
        }
    };
    /// hi, ls, ge, lt, gt, le (conditions 8 to 13): 217's table, as Verilog.
    const cond_cases =
        \\      8: pass = c && !z;
        \\      9: pass = !c || z;
        \\      10: pass = (n == v);
        \\      11: pass = (n != v);
        \\      12: pass = !z && (n == v);
        \\      13: pass = z || (n != v);
    ;

    const cond_module =
        \\module arm_cond(input [3:0] cond, input n, input z, input c, input v, output reg pass);
        \\  always @* begin
        \\    case (cond)
        \\      0: pass = z;
        \\      1: pass = !z;
        \\      2: pass = c;
        \\      3: pass = !c;
        \\      4: pass = n;
        \\      5: pass = !n;
        \\      6: pass = v;
        \\      7: pass = !v;
        \\
    ++ cond_cases ++
        \\
        \\      14: pass = 1;
        \\      default: pass = 0;
        \\    endcase
        \\  end
        \\endmodule
        \\
    ;

    /// What goes into the adder for each subtracting operation. The defaults
    /// (x = a, w = b, carry_in = 0) are already right for ADD and CMN, and
    /// ADC is done for you. `begin ... end` groups several statements.
    const adder_inputs =
        \\      SUB, CMP: begin w = ~b; carry_in = 1; end
        \\      SBC: begin w = ~b; carry_in = c_in; end
        \\      RSB: begin x = b; w = ~a; carry_in = 1; end
        \\      RSC: begin x = b; w = ~a; carry_in = c_in; end
    ;

    /// The result and flags of an arithmetic operation, from the 33-bit sum.
    /// Overflow (217): the result's sign differs from the sign of BOTH adder
    /// inputs. `^` is XOR, on single bits here.
    const adder_flags =
        \\      y = sum[31:0];
        \\      c = sum[32];
        \\      v = (x[31] ^ y[31]) & (w[31] ^ y[31]);
    ;

    const alu_module =
        \\module arm_alu(
        \\  input [3:0] op, input [31:0] a, input [31:0] b,
        \\  input c_in, input v_in,      // the C and V flags before
        \\  input shifter_carry,         // the barrel shifter's carry out
        \\  output reg [31:0] y, output n, output z, output reg c, output reg v,
        \\  output writes                // 0 for tst, teq, cmp, cmn
        \\);
        \\  localparam AND = 0, EOR = 1, SUB = 2, RSB = 3, ADD = 4, ADC = 5, SBC = 6, RSC = 7,
        \\             TST = 8, TEQ = 9, CMP = 10, CMN = 11, ORR = 12, MOV = 13, BIC = 14, MVN = 15;
        \\  reg [31:0] x, w;      // the adder's two inputs
        \\  reg carry_in;
        \\  reg arithmetic;
        \\  reg [32:0] sum;
        \\  always @* begin
        \\    x = a; w = b; carry_in = 0; arithmetic = 1;
        \\    case (op)
        \\      ADD, CMN: begin end
        \\      ADC: carry_in = c_in;
        \\
    ++ adder_inputs ++
        \\
        \\      default: arithmetic = 0;
        \\    endcase
        \\    sum = {1'b0, x} + {1'b0, w} + {32'b0, carry_in};
        \\    if (arithmetic) begin
        \\
    ++ adder_flags ++
        \\
        \\    end else begin
        \\      case (op)
        \\        AND, TST: y = a & b;
        \\        EOR, TEQ: y = a ^ b;
        \\        ORR: y = a | b;
        \\        MOV: y = b;
        \\        BIC: y = a & ~b;
        \\        default: y = ~b;       // MVN
        \\      endcase
        \\      c = shifter_carry;
        \\      v = v_in;
        \\    end
        \\  end
        \\  assign n = y[31];
        \\  assign z = (y == 0);
        \\  assign writes = (op[3:2] != 2'b10);   // opcodes 8 to 11 only set flags
        \\endmodule
        \\
    ;

    /// Shifts right by n, where n is 1 to 255 (0 was dealt with above).
    /// LSR: zeros come in. Below 32 the last bit out is value[n - 1]; at
    /// exactly 32 it is value[31]; beyond that it's 0. The result is 0 from
    /// 32 up.
    /// ASR: copies of the sign bit come in. From 32 up, the result is the
    /// sign bit 32 times and the carry is the sign bit.
    /// LSL, just above in the module, is the pattern to follow.
    const right_shifts =
        \\        LSR: begin
        \\          out = (n < 32) ? value >> n : 0;
        \\          c_out = (n <= 32) ? value[n - 1] : 0;
        \\        end
        \\        ASR: begin
        \\          if (n < 32) begin
        \\            out = $signed(value) >>> n;
        \\            c_out = value[n - 1];
        \\          end else begin
        \\            out = {32{value[31]}};
        \\            c_out = value[31];
        \\          end
        \\        end
    ;

    const shifter_module =
        \\module arm_shifter(
        \\  input [1:0] kind, input [31:0] value, input [7:0] amount,
        \\  input from_insn,   // the amount is an instruction's 5-bit field, where 0 is special
        \\  input c_in, output reg [31:0] out, output reg c_out
        \\);
        \\  localparam LSL = 0, LSR = 1, ASR = 2, ROR = 3;
        \\  reg [7:0] n;
        \\  always @* begin
        \\    n = amount;
        \\    if (from_insn && amount == 0 && (kind == LSR || kind == ASR)) n = 32;
        \\    out = value;       // the defaults: a shift by 0 changes nothing
        \\    c_out = c_in;
        \\    if (from_insn && amount == 0 && kind == ROR) begin
        \\      out = {c_in, value[31:1]};   // rrx: one place right, through the carry
        \\      c_out = value[0];
        \\    end else if (n != 0) begin
        \\      case (kind)
        \\        LSL: begin
        \\          out = (n < 32) ? value << n : 0;
        \\          c_out = (n <= 32) ? value[32 - n] : 0;
        \\        end
        \\
    ++ right_shifts ++
        \\
        \\        ROR: begin
        \\          out = (value >> n[4:0]) | (value << (6'd32 - n[4:0]));
        \\          c_out = out[31];
        \\        end
        \\      endcase
        \\    end
        \\  end
        \\endmodule
        \\
    ;

    const datapath_modules = cond_module ++ alu_module ++ shifter_module;
    /// Where a branch goes: pc + 8 + the offset in WORDS (bits 23..0, signed).
    /// Widen it to 32 bits with copies of its sign bit, insn[23], on top
    /// ({6{bit}} is six copies), and two zero bits below (that's "times 4").
    const branch_target = "pc + 8 + {{6{insn[23]}}, insn[23:0], 2'b00}";

    /// EXEC, for a branch whose condition holds. `bl` (bit 24 of the
    /// instruction) first saves the return address in r[14]. The defaults
    /// just above this in the module already said `pc <= pc + 4`: a later
    /// `<=` to the same register wins (211).
    const exec_branch =
        \\              if (insn[24]) r[14] <= pc + 4;
        \\              pc <= target;
    ;

    /// EXEC, for a data-processing instruction. If it has the S bit, the four
    /// flags take the ALU's (alu_n, alu_z, alu_c, alu_v). If the operation
    /// produces a result (alu_writes; cmp and friends don't), alu_y goes to
    /// register rd, and when rd is 15 that means: into pc.
    const exec_data =
        \\              if (s_bit) begin
        \\                fn <= alu_n; fz <= alu_z; fc <= alu_c; fv <= alu_v;
        \\              end
        \\              if (alu_writes) begin
        \\                if (rd == 15) pc <= alu_y;
        \\                else r[rd] <= alu_y;
        \\              end
    ;

    const cpu_part1 =
        \\module arm_cpu(
        \\  input clk, input reset,
        \\  output [31:0] mem_addr,     // the bus: which address,
        \\  output [31:0] mem_wdata,    // what to write there,
        \\  output [3:0] mem_wstrb,     // which of the word's four bytes to write (0: none),
        \\  input [31:0] mem_rdata,     // and what the memory read (one cycle later)
        \\  output reg halted,          // stopped at a swi
        \\  output reg retired          // high for one cycle after each finished instruction
        \\);
        \\  localparam FETCH = 0, EXEC = 1, LOAD = 2;
        \\  reg [1:0] state;
        \\  reg [31:0] r [0:14];
        \\  reg [31:0] pc;
        \\  reg fn, fz, fc, fv;
        \\  reg [31:0] insn_q;          // the instruction, kept for a LOAD cycle
        \\  wire [31:0] insn = (state == EXEC) ? mem_rdata : insn_q;
        \\
        \\  // decode: names for groups of bits
        \\  wire [3:0] rn = insn[19:16];
        \\  wire [3:0] rd = insn[15:12];
        \\  wire [3:0] rs = insn[11:8];
        \\  wire [3:0] rm = insn[3:0];
        \\  wire s_bit = insn[20];
        \\  wire is_swi = (insn[27:24] == 4'b1111);
        \\  wire is_branch = (insn[27:25] == 3'b101);
        \\  wire is_mul = (insn[27:22] == 6'b000000) && (insn[7:4] == 4'b1001);
        \\  wire is_dp = (insn[27:26] == 2'b00) && !is_mul;
        \\  wire is_mem = (insn[27:26] == 2'b01);
        \\
        \\  // the register file, read side. r15 reads as pc + 8.
        \\  wire [31:0] rn_val = (rn == 15) ? pc + 8 : r[rn];
        \\  wire [31:0] rd_val = (rd == 15) ? pc + 8 : r[rd];
        \\  wire [31:0] rs_val = (rs == 15) ? pc + 8 : r[rs];
        \\  wire [31:0] rm_val = (rm == 15) ? pc + 8 : r[rm];
        \\
        \\  wire pass;
        \\  arm_cond condition(insn[31:28], fn, fz, fc, fv, pass);
        \\
        \\  // Operand 2, through the barrel shifter. A constant is "8 bits,
        \\  // rotated right by twice the 4-bit rotate field": a ROR like any other.
        \\  wire dp_imm = is_dp && insn[25];
        \\  wire by_register = is_dp && !insn[25] && insn[4];
        \\  wire [31:0] sh_out;
        \\  wire sh_carry;
        \\  arm_shifter shifter(
        \\    dp_imm ? 2'd3 : insn[6:5],
        \\    dp_imm ? {24'b0, insn[7:0]} : rm_val,
        \\    dp_imm ? {3'b0, insn[11:8], 1'b0} : (by_register ? rs_val[7:0] : {3'b0, insn[11:7]}),
        \\    !dp_imm && !by_register,
        \\    fc, sh_out, sh_carry);
        \\
        \\  wire [31:0] alu_y;
        \\  wire alu_n, alu_z, alu_c, alu_v, alu_writes;
        \\  arm_alu alu(insn[24:21], rn_val, sh_out, fc, fv, sh_carry, alu_y, alu_n, alu_z, alu_c, alu_v, alu_writes);
        \\
        \\  wire [31:0] product = rm_val * rs_val;
        \\  wire [31:0] target =
    ++ " " ++ branch_target ++ ";\n\n";

    const cpu_part2 =
        \\
        \\  always @(posedge clk) begin
        \\    retired <= 0;
        \\    if (reset) begin
        \\      pc <= 0; state <= FETCH; halted <= 0;
        \\      fn <= 0; fz <= 0; fc <= 0; fv <= 0;
        \\    end else if (!halted) begin
        \\      case (state)
        \\        FETCH: state <= EXEC;
        \\        EXEC: begin
        \\          // the defaults: this instruction is done, the next one follows it
        \\          insn_q <= mem_rdata;
        \\          state <= FETCH;
        \\          retired <= 1;
        \\          pc <= pc + 4;
        \\          if (pass) begin
        \\            if (is_swi) begin
        \\              halted <= 1; retired <= 0; pc <= pc;
        \\            end else if (is_branch) begin
        \\
    ++ exec_branch ++
        \\
        \\            end else if (is_mul) begin
        \\              r[rn] <= product;    // mul keeps its destination where rn usually is
        \\              if (s_bit) begin fn <= product[31]; fz <= (product == 0); end
        \\            end else if (is_dp) begin
        \\
    ++ exec_data ++
        \\
        \\            end else if (is_mem) begin
        \\
    ;

    const cpu_part3 =
        \\
        \\            end else begin
        \\              halted <= 1; retired <= 0; pc <= pc;   // not an instruction we know
        \\            end
        \\          end
        \\        end
        \\        LOAD: begin
        \\
    ;

    const cpu_part4 =
        \\
        \\        end
        \\        default: state <= FETCH;
        \\      endcase
        \\    end
        \\  end
        \\endmodule
        \\
    ;

    /// The whole CPU, given the three pieces that deal with memory: the bus
    /// wiring, what EXEC does for a load or store, and the LOAD state.
    fn cpuSource(comptime bus: []const u8, comptime exec_mem: []const u8, comptime load_state: []const u8) []const u8 {
        return cpu_part1 ++ bus ++ cpu_part2 ++ exec_mem ++ cpu_part3 ++ load_state ++ cpu_part4;
    }
    /// Which address a load or store uses: `moved` or the plain `rn_val`.
    const mem_address = "insn[24] ? moved : rn_val";

    /// The four write strobes. When not `storing`: none. For a byte
    /// (`is_byte`): only the one for the byte the address's two low bits
    /// name, which is 4'b0001 shifted left by them. For a word: all four.
    const write_strobes = "!storing ? 4'b0000 : is_byte ? (4'b0001 << addr[1:0]) : 4'b1111";

    /// EXEC, for a load or store whose condition holds. The defaults above
    /// it said: state <= FETCH, retired <= 1, pc <= pc + 4.
    /// A load (`is_load`) overrides all three and changes no register.
    /// A store is finished here; the bus wiring below does the storing
    /// itself, and what is left for EXEC is rn, if `updates_rn`.
    const exec_load_store =
        \\              if (is_load) begin
        \\                state <= LOAD; retired <= 0; pc <= pc;
        \\              end else begin
        \\                if (updates_rn) r[rn] <= moved;
        \\              end
    ;

    /// The LOAD state. rn first, if `updates_rn`; then `loaded` goes to rd
    /// (so that when they are the same register, the load wins). As in 220,
    /// rd == 15 means pc; otherwise pc moves on by 4. Then the instruction
    /// is done: retire it, and back to FETCH.
    const load_cycle =
        \\          if (updates_rn) r[rn] <= moved;
        \\          if (rd == 15) pc <= loaded;
        \\          else begin
        \\            r[rd] <= loaded;
        \\            pc <= pc + 4;
        \\          end
        \\          retired <= 1;
        \\          state <= FETCH;
    ;

    const bus_wiring =
        \\  // a load or a store: where, and what
        \\  wire is_load = insn[20];
        \\  wire is_byte = insn[22];
        \\  wire [31:0] offset = insn[25] ? sh_out : {20'b0, insn[11:0]};
        \\  wire [31:0] moved = insn[23] ? rn_val + offset : rn_val - offset;
        \\  wire updates_rn = !insn[24] || insn[21];
        \\  wire [31:0] addr =
    ++ " " ++ mem_address ++ ";\n" ++
        \\  // During EXEC of a load or store, the bus is the instruction's. Otherwise it fetches.
        \\  wire on_bus = (state == EXEC) && pass && is_mem;
        \\  wire storing = on_bus && !is_load;
        \\  assign mem_addr = on_bus ? addr : pc;
        \\  assign mem_wdata = is_byte ? {4{rd_val[7:0]}} : rd_val;
        \\  assign mem_wstrb =
    ++ " " ++ write_strobes ++ ";\n" ++
        \\  // what a load gets: the word, or one byte of it, with zeros above
        \\  wire [7:0] loaded_byte = mem_rdata >> {addr[1:0], 3'b000};
        \\  wire [31:0] loaded = is_byte ? {24'b0, loaded_byte} : mem_rdata;
        \\
    ;

    /// The finished processor.
    const arm_cpu = cpuSource(bus_wiring, exec_load_store, load_cycle);
    // The bench: a clock, 64 KB of block RAM holding the program, and a line
    // of text after every instruction, with pc, r0 to r14 and the flags.
    const cosim_bench_head =
        \\module bench;
        \\  reg clk = 0;
        \\  reg reset = 1;
        \\  wire [31:0] addr, wdata;
        \\  wire [3:0] wstrb;
        \\  reg [31:0] rdata;
        \\  wire halted, retired;
        \\  reg [31:0] mem [0:16383];
        \\  arm_cpu dut(clk, reset, addr, wdata, wstrb, rdata, halted, retired);
        \\  always #1 clk = ~clk;
        \\  integer i;
        \\  integer cycles = 0;
        \\  always @(posedge clk) begin
        \\    rdata <= mem[addr[15:2]];   // a block RAM: the answer arrives at the next edge
        \\    if (wstrb[0]) mem[addr[15:2]][7:0] <= wdata[7:0];
        \\    if (wstrb[1]) mem[addr[15:2]][15:8] <= wdata[15:8];
        \\    if (wstrb[2]) mem[addr[15:2]][23:16] <= wdata[23:16];
        \\    if (wstrb[3]) mem[addr[15:2]][31:24] <= wdata[31:24];
        \\    if (!reset) cycles <= cycles + 1;
        \\  end
        \\  always @(posedge clk) if (retired)
        \\    $display("%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %b%b%b%b", dut.pc,
        \\      dut.r[0], dut.r[1], dut.r[2], dut.r[3], dut.r[4], dut.r[5], dut.r[6], dut.r[7],
        \\      dut.r[8], dut.r[9], dut.r[10], dut.r[11], dut.r[12], dut.r[13], dut.r[14],
        \\      dut.fn, dut.fz, dut.fc, dut.fv);
        \\  initial #4000000 begin $display("timeout"); $finish; end
        \\  initial begin
        \\    for (i = 0; i < 16384; i = i + 1) mem[i] = 0;
        \\    for (i = 0; i < 15; i = i + 1) dut.r[i] = 0;
        \\
    ;

    const cosim_bench_tail =
        \\    repeat (2) @(negedge clk);
        \\    reset = 0;
        \\    wait (halted);
        \\    @(negedge clk);
        \\    $display("halted %0d", cycles);
        \\    $finish;
        \\  end
        \\endmodule
        \\
    ;

    const Cosim = struct { instructions: usize, cycles: usize };

    /// Runs the assembly `source` on the Verilog CPU and on 218's emulator,
    /// from address 0, until a swi, and checks that they agree after every
    /// instruction. Stay inside what 218's emulator implements (what 216's
    /// assembler writes): the Verilog CPU decodes some other bit patterns
    /// too (a multiply with bit 21 set, a compare without S), and the two
    /// would part ways there.
    fn cosim(cpu_verilog: []const u8, source: []const u8) !Cosim {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        var line_no: usize = 0;
        const prog = assemble(alloc, source, 0, &line_no) catch |err| {
            std.debug.print("assembling failed on line {d}: {s}\n", .{ line_no, @errorName(err) });
            return err;
        };

        var bench: std.Io.Writer.Allocating = .init(alloc);
        try bench.writer.writeAll(cosim_bench_head);
        var at: u32 = 0;
        while (at < prog.code.len) : (at += 4) try bench.writer.print("    mem[{d}] = 32'h{x};\n", .{ at / 4, prog.word(at) });
        try bench.writer.writeAll(cosim_bench_tail);
        const trace = try simulateOrSkip(alloc, try std.mem.concat(alloc, u8, &.{ datapath_modules, cpu_verilog, bench.written() }));

        var board = try Board.init(alloc, 0x10000);
        board.load(0, prog.code);
        var cpu: Cpu = .{};
        var lines = std.mem.tokenizeScalar(u8, trace, '\n');
        var count: usize = 0;
        while (true) : (count += 1) {
            const pc = cpu.r[PC];
            const insn = board.read(pc, 4) catch 0;
            const event = cpu.step(&board);
            const line = lines.next() orelse "(nothing: the simulation ended)";
            if (event != .ok) {
                if (event != .swi) {
                    // not the end of the program: an instruction the emulator
                    // doesn't do (a test that strays outside the subset both
                    // CPUs implement), or a bad address
                    std.debug.print("\nafter {d} instructions the emulator stopped ({any}) at pc 0x{x}, instruction 0x{x:0>8}\n", .{ count, event, pc, insn });
                    return error.CpusDisagree;
                }
                // the emulator has reached the swi: so must the Verilog have
                if (std.mem.startsWith(u8, line, "halted ")) {
                    return .{ .instructions = count, .cycles = try std.fmt.parseInt(usize, line["halted ".len..], 10) };
                }
                std.debug.print("\nafter {d} instructions the emulator stopped ({any}), but the Verilog CPU went on:\n  {s}\n", .{ count, event, line });
                return error.CpusDisagree;
            }
            // what the emulator says the state is now, in the bench's format
            var want: std.Io.Writer.Allocating = .init(alloc);
            try want.writer.print("{x:0>8}", .{cpu.r[PC]});
            for (cpu.r[0..15]) |value| try want.writer.print(" {x:0>8}", .{value});
            try want.writer.print(" {d}{d}{d}{d}", .{ @intFromBool(cpu.flags.n), @intFromBool(cpu.flags.z), @intFromBool(cpu.flags.c), @intFromBool(cpu.flags.v) });
            if (std.mem.eql(u8, want.written(), line)) continue;

            std.debug.print("\ninstruction {d}, the word 0x{x:0>8} at address 0x{x}: the CPUs disagree afterwards.\n", .{ count + 1, insn, pc });
            std.debug.print("            pc       r0       r1       r2       r3       r4       r5       r6       r7       r8       r9       r10      r11      r12      sp       lr       NZCV\n", .{});
            std.debug.print("  emulator  {s}\n  Verilog   {s}\n", .{ want.written(), line });
            return error.CpusDisagree;
        }
    }
};
