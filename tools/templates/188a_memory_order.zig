//
// ─── Exercise 188a: every load and store in order ─────────────────────
//
// 188's interpreter runs whatever it's given. 10-411's week 2 is stricter:
// "Loads and stores must be fully ordered for programs to be valid." A
// program that writes a buffer and also reads or writes it somewhere
// else, with nothing saying which comes first, is REJECTED before it runs:
//
//     %buf = extern [] slot=0 dtype=i32
//     %a   = store %buf 1
//     %b   = store %buf 2
//     %t   = assert (after %buf %a %b) 2
//
// AFTER says both stores happen before the read, but not which of the two
// goes first. 188 runs AFTER's deps left to right, so it says 2, and with
// %b %a it would say 1. A compiler that puts each store in a kernel of its
// own could run them in either order, or at the same time. The fix is to
// say which: %b = store (after %buf %a) 2.
//
// The gist gives week 2 three recursive properties for this. tinygrad has
// all three, in tinygrad/uop/ops.py:
//
//   addrspace      where a value lives. A BUFFER, an EXTERN or an ALLOC
//                  is GLOBAL memory, and a PARAM says which it is
//                  (addrspace=, 186). An INDEX, an AFTER or a movement op
//                  of memory is still that memory: a VIEW of it. A LOAD
//                  brings a value into the ALU, and everything else
//                  computes there. (tinygrad's version has more cases:
//                  LOCAL memory, registers, the GPU's ops.)
//   storage_base   for a GLOBAL u, the buffer it's a view of: follow
//                  src[0] down through the views. (tinygrad's stops at an
//                  INDEX; ours goes through, since an INDEX into a buffer
//                  touches that buffer.)
//   accesses       for each buffer, the UOps that touch it. A STORE writes
//                  its target's buffer. Every other op that takes memory
//                  as a src reads it: a LOAD, and also an ADD or an ASSERT
//                  given memory as a value, the way 188 runs
//                  `add (index %buf %i) 1` and
//                  `assert (after %buf %done) [0 1 2]`. A view isn't an
//                  access itself: its users are. And a CALL handed memory
//                  as an argument may write it (a kernel, 194).
//
// Then the rule. Two accesses are ordered when one depends on the other:
// it's in the other's srcs, all the way down. For each buffer, every pair
// of accesses with a write in it must be ordered. Two reads can go in
// either order, since they see the same thing.
//
// The check is blunt, like the sentence in the spec. It doesn't look at
// indexes, so two stores to DIFFERENT elements of one buffer still need
// an order. Proving them apart takes 185's bounds, and even tinygrad only
// does that for the stores inside one kernel.
//
// YOUR TASK: what a view is, a view's addrspaceOf(), the walk in
// storageBase(), which accesses write, and the rule in checkOrdered().
//
const std = @import("std");

/// INDEX, AFTER and the movement ops: memory in, the same memory out.
fn isView(op: Op) bool {
    return ⟪op == .index or op == .after or op.isMovement()|||???⟫;
}

/// Where u's value lives. (tinygrad: UOp.addrspace)
fn addrspaceOf(u: *const UOp) AddrSpace {
    if (u.dtype == .void) return .ALU; // a STORE or an END: no value at all
    if (isView(u.op)) return ⟪addrspaceOf(u.src[0])|||???⟫;
    return switch (u.op) {
        .buffer, .@"extern", .alloc, .param => u.arg.param.space,
        else => .ALU, // a LOAD, a literal, an ALU op: a plain value
    };
}

/// The buffer u is a view of, or null if u isn't memory. (tinygrad:
/// UOp.storage_base)
fn storageBase(u: *const UOp) ?*const UOp {
    if (addrspaceOf(u) != .GLOBAL) return null;
    var m = u;
    while (⟪isView(m.op)|||???⟫) m = m.src[0];
    return m;
}

const Access = struct { by: *const UOp, write: bool };

/// Each buffer, and the UOps that access it, in toposort order.
const Accesses = std.AutoArrayHashMapUnmanaged(*const UOp, std.ArrayList(Access));

/// Every access in root's program. CALL bodies aren't walked into (their
/// PARAMs are the call's business, 184): the CALL itself is the access.
fn collectAccesses(g: *Graph, root: *const UOp) Error!Accesses {
    var acc: Accesses = .empty;
    for (toposort(g, root, false)) |u| {
        for (u.src, 0..) |s, i| {
            // a view's src[0] is the view's own memory: its users access it
            if (i == 0 and isView(u.op)) continue;
            if (u.op == .call and i == 0) continue; // the body, not a value
            const buf = storageBase(s) orelse {
                if (u.op == .store and i == 0) return g.fail("a STORE needs memory to store to");
                continue;
            };
            const write = ⟪(u.op == .store and i == 0) or u.op == .call|||???⟫;
            const list = acc.getOrPut(g.alloc, buf) catch @panic("out of memory");
            if (!list.found_existing) list.value_ptr.* = .empty;
            list.value_ptr.append(g.alloc, .{ .by = u, .write = write }) catch @panic("out of memory");
        }
    }
    return acc;
}

/// Is `before` in after's srcs, all the way down (or after itself)?
fn dependsOn(g: *Graph, after: *const UOp, before: *const UOp) bool {
    return std.mem.indexOfScalar(*const UOp, toposort(g, after, false), before) != null;
}

/// Week 2's rule: every pair of accesses to one buffer that includes a
/// write is ordered.
fn checkOrdered(g: *Graph, root: *const UOp) Error!void {
    var acc = try collectAccesses(g, root);
    for (acc.values()) |list| {
        for (list.items, 0..) |a, i| {
            for (list.items[i + 1 ..]) |b| {
                if (⟪!a.write and !b.write|||???⟫) continue; // two reads: any order
                if (⟪!dependsOn(g, a.by, b.by) and !dependsOn(g, b.by, a.by)|||???⟫)
                    return g.fail("two accesses to one buffer, one a write, with no order between them: AFTER one on the other");
            }
        }
    }
}

/// A file's program: its asserts and its last line, the way 188 runs it.
fn programOf(g: *Graph, text: []const u8) Error!*const UOp {
    const lines = try parseLines(g, text);
    var roots: std.ArrayList(*const UOp) = .empty;
    for (lines, 0..) |line, i| {
        if (line.op == .assert or i == lines.len - 1) roots.append(g.alloc, line) catch @panic("out of memory");
    }
    return g.sink(roots.items);
}

const t = std.testing;

fn checkText(g: *Graph, text: []const u8) Error!void {
    return checkOrdered(g, try programOf(g, text));
}

fn expectOrdered(text: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    checkText(&g, text) catch |err| {
        std.debug.print("rejected ({s}):\n{s}\n", .{ g.why, text });
        return err;
    };
}

fn expectUnordered(text: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    if (checkText(&g, text)) |_| {
        std.debug.print("accepted, but its accesses aren't ordered:\n{s}\n", .{text});
        return error.TestUnexpectedResult;
    } else |_| {}
}

test "addrspace and storage_base" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const buf = g.externBuf(0, .i32, 4);
    const w = try g.store(buf, g.ints(&.{ 1, 2, 3, 4 }));
    const view = try g.index(try g.after(buf, &.{w}), &.{g.int(1)});
    try t.expectEqual(.GLOBAL, addrspaceOf(buf));
    try t.expectEqual(.GLOBAL, addrspaceOf(view));
    try t.expectEqual(buf, storageBase(view).?);
    try t.expectEqual(buf, storageBase(try g.after(buf, &.{w})).?);
    try t.expectEqual(buf, storageBase(try g.index(buf, &.{g.int(0)})).?);
    const grid = try g.permute(try g.reshape(buf, &.{ 2, 2 }), &.{ 1, 0 });
    try t.expectEqual(.GLOBAL, addrspaceOf(grid));
    try t.expectEqual(buf, storageBase(grid).?);
    // a LOAD, and anything computed, is a value in the ALU
    const loaded = try g.load(view);
    try t.expectEqual(.ALU, addrspaceOf(loaded));
    try t.expectEqual(null, storageBase(loaded));
    try t.expectEqual(.ALU, addrspaceOf(try g.add(loaded, g.int(1))));
    try t.expectEqual(.ALU, addrspaceOf(w)); // void
    // an INDEX or an AFTER of a value is a value
    try t.expectEqual(.ALU, addrspaceOf(try g.index(g.ints(&.{ 10, 20 }), &.{g.int(1)})));
    try t.expectEqual(null, storageBase(try g.after(g.int(7), &.{w})));
    // a PARAM says where it lives: GLOBAL unless it says ALU
    try t.expectEqual(.GLOBAL, addrspaceOf(g.param(0, .i32, 4)));
    const scalar = try g.new(.param, &.{try g.stack(&.{})}, .{ .param = .{ .slot = 0, .dtype = .i32, .space = .ALU } });
    try t.expectEqual(.ALU, addrspaceOf(scalar));
    try t.expectEqual(null, storageBase(scalar));
    try t.expectEqual(.GLOBAL, addrspaceOf(g.local(1, .f32, 8)));
    try t.expectEqual(.GLOBAL, addrspaceOf(g.buffer(2, .f32, 8)));
}

test "the accesses of week 2's example: a write, then a read" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const root = try programOf(&g,
        \\%buf = extern [] slot=0 dtype=i32
        \\%write = store %buf 7
        \\%ready = after %buf %write
        \\%value = load %ready
        \\%test = assert %value 7
    );
    var acc = try collectAccesses(&g, root);
    try t.expectEqual(1, acc.count());
    const buf = g.externBuf(0, .i32, null);
    const list = acc.get(buf).?.items;
    try t.expectEqual(2, list.len); // the AFTER is a view, not an access
    try t.expectEqual(Access{ .by = try g.store(buf, g.int(7)), .write = true }, list[0]);
    try t.expectEqual(.load, list[1].by.op);
    try t.expect(!list[1].write);
    try checkOrdered(&g, root);
}

test "the accesses of week 3's example: the loop's store, then the assert" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const root = try programOf(&g,
        \\%buf = extern 3 slot=0 dtype=f32
        \\%i = range 3 slot=0
        \\%write = store (index %buf %i) (cast %i dtype=f32)
        \\%done = end %write %i
        \\%test = assert (after %buf %done) [0.0 1.0 2.0]
    );
    var acc = try collectAccesses(&g, root);
    const list = acc.get(g.externBuf(0, .f32, 3)).?.items;
    try t.expectEqual(2, list.len); // not the INDEX, not the AFTER
    try t.expectEqual(.store, list[0].by.op);
    try t.expect(list[0].write);
    try t.expectEqual(.assert, list[1].by.op);
    try t.expect(!list[1].write);
    try checkOrdered(&g, root);
}

test "10-411's examples are in order" {
    try expectOrdered("%sum = add 2 3\n%test = assert %sum 5"); // no memory at all
    try expectOrdered(
        \\%x = param [] slot=0 dtype=i32 addrspace=ALU
        \\%s = add %x %x
        \\%v = call %s 3
        \\%t = assert %v 6
    );
}

test "two stores need an order" {
    try expectUnordered(
        \\%buf = extern [] slot=0 dtype=i32
        \\%a = store %buf 1
        \\%b = store %buf 2
        \\%t = assert (after %buf %a %b) 2
    );
    try expectOrdered(
        \\%buf = extern [] slot=0 dtype=i32
        \\%a = store %buf 1
        \\%b = store (after %buf %a) 2
        \\%t = assert (after %buf %b) 2
    );
    // different elements, still no order: the check doesn't read indexes
    try expectUnordered(
        \\%buf = extern 2 slot=0 dtype=i32
        \\%a = store (index %buf 0) 1
        \\%b = store (index %buf 1) 2
        \\%t = assert (after %buf %a %b) [1 2]
    );
    try expectOrdered(
        \\%buf = extern 2 slot=0 dtype=i32
        \\%a = store (index %buf 0) 1
        \\%b = store (index (after %buf %a) 1) 2
        \\%t = assert (after %buf %b) [1 2]
    );
}

test "a read needs an order with every write" {
    // the read doesn't wait for the store: 190's ignoreAfter bug, caught
    // before anything runs
    try expectUnordered(
        \\%buf = extern [] slot=0 dtype=i32
        \\%w = store %buf 7
        \\%v = load %buf
        \\%t = assert (after %v %w) 7
    );
    try expectUnordered(
        \\%buf = extern 3 slot=0 dtype=i32
        \\%i = range 3 slot=0
        \\%done = end (store (index %buf %i) %i) %i
        \\%t = assert (after (add (index %buf 0) 0) %done) 0
    );
    // a read that comes BEFORE the write, and the write knows it: in order
    try expectOrdered(
        \\%buf = extern [] slot=0 dtype=i32
        \\%v = load %buf
        \\%w = store %buf (add %v 1)
        \\%t = assert (after %buf %w) 1
    );
    // the same read by an ALU op, of the bare buffer, written after
    try expectOrdered(
        \\%buf = extern [] slot=0 dtype=i32
        \\%w = store %buf (add %buf 1)
        \\%t = assert (after %buf %w) 1
    );
}

test "reads can go in any order, and buffers don't order each other" {
    try expectOrdered(
        \\%buf = extern 2 slot=0 dtype=i32
        \\%t = assert (add (load (index %buf 0)) (load (index %buf 1))) 0
    );
    try expectOrdered(
        \\%x = extern [] slot=0 dtype=i32
        \\%y = extern [] slot=1 dtype=i32
        \\%a = store %x 1
        \\%b = store %y 2
        \\%t = assert (add (load (after %x %a)) (load (after %y %b))) 3
    );
    // ...but a read of y that doesn't wait for y's store is a race
    try expectUnordered(
        \\%x = extern [] slot=0 dtype=i32
        \\%y = extern [] slot=1 dtype=i32
        \\%a = store %x 1
        \\%b = store %y 2
        \\%t = assert (add (load (after %x %a %b)) (load %y)) 3
    );
}

test "views: reshapes and permutes of memory are the same memory" {
    try expectUnordered(
        \\%buf = extern 4 slot=0 dtype=i32
        \\%w = store %buf [1 2 3 4]
        \\%m = permute (reshape %buf [2 2]) [1 0]
        \\%t = assert (after (add (index %m 1 0) 0) %w) 2
    );
    try expectOrdered(
        \\%buf = extern 4 slot=0 dtype=i32
        \\%w = store %buf [1 2 3 4]
        \\%m = permute (reshape (after %buf %w) [2 2]) [1 0]
        \\%t = assert (index %m 1 0) 2
    );
}

test "copying a buffer reads it, and writes the other" {
    // x is only read, by the copy and by the add, in either order
    try expectOrdered(
        \\%x = extern 2 slot=0 dtype=i32
        \\%y = extern 2 slot=1 dtype=i32
        \\%c = store %y %x
        \\%t = assert (after (add (index %x 1) 0) %c) 0
    );
    // y is written by the copy, and read by the add, which doesn't wait
    try expectUnordered(
        \\%x = extern 2 slot=0 dtype=i32
        \\%y = extern 2 slot=1 dtype=i32
        \\%c = store %y %x
        \\%t = assert (after (add (index %y 1) 0) %c) 0
    );
}

test "a CALL handed memory may write it" {
    const kernels =
        \\%p = param [] slot=0 dtype=i32
        \\%k1 = store %p 1
        \\%k2 = store %p 2
        \\%buf = extern [] slot=0 dtype=i32
        \\
    ;
    try expectUnordered(kernels ++
        \\%c1 = call %k1 %buf
        \\%c2 = call %k2 %buf
        \\%t = assert (after %buf %c1 %c2) 2
    );
    try expectOrdered(kernels ++
        \\%c1 = call %k1 %buf
        \\%c2 = call %k2 (after %buf %c1)
        \\%t = assert (after %buf %c2) 2
    );
    // a scalar ALU argument isn't memory at all
    try expectOrdered(
        \\%x = param [] slot=0 dtype=i32 addrspace=ALU
        \\%v = call (add %x 1) 2
        \\%w = call (add %x 2) 1
        \\%t = assert (add %v %w) 6
    );
}

test "a STORE needs memory" {
    try expectUnordered("%w = store 7 8");
    try expectUnordered("%w = store (add 1 2) 8");
}

test "the race is real: 188 gives either answer" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var it = Interp.init(&g);
    // one interpreter, two orders of AFTER's srcs, two answers
    try runUir(&it,
        \\%buf = extern [] slot=0 dtype=i32
        \\%a = store %buf 1
        \\%b = store %buf 2
        \\%t = assert (after %buf %a %b) 2
    );
    var g2 = Graph.init(arena.allocator());
    var it2 = Interp.init(&g2);
    try runUir(&it2,
        \\%buf = extern [] slot=0 dtype=i32
        \\%a = store %buf 1
        \\%b = store %buf 2
        \\%t = assert (after %buf %b %a) 1
    );
}

// 188's interpreter, without 189's movement ops, which this file doesn't run.
fn evalMovement(it: *Interp, u: *const UOp, x: Value) RunError!Value {
    _ = u;
    _ = x;
    return it.fail(error.Spec, "movement ops come in 189");
}

fn evalReduce(it: *Interp, u: *const UOp) RunError!Value {
    _ = u;
    return it.fail(error.Spec, "REDUCE comes in 189");
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include dtypes

//@include uop_core

//@include uop_rules

//@include alu

//@include substitute

//@include uir_parse

//@include interp
