//! `zig build` checks your exercises in order and stops at the first one
//! that doesn't pass yet. Fix it, run `zig build` again, repeat.
//!
//!   zig build                  check everything, in order
//!   zig build -Dwatch          the same, staying on: each save checks the file again
//!   zig build -Dn=7            check only exercise 7 (-Dn=190 checks 190, 190a and 190b)
//!   zig build -Dchapter=3      check only chapter 3 (the chapters of README.md)
//!   zig build -Dpart=2         check only Part II, with its checkpoint (-Dpart=II works too)
//!   zig build -Dpath=compiler  follow a learning path from README.md (-Dpath=list lists them)
//!   zig build -Dcheckpoint=2   check only checkpoint 2 (the from-memory review of Part II)
//!   zig build -Dhard           the same course with no blanks: write whole functions
//!   zig build -Dsolutions      check the reference solutions instead
//!   zig build -Dfresh          recheck everything, even exercises that passed before
//!   zig build -Dprogress       progress bars by part and chapter, and what to do next
//!   zig build -Dlist           every exercise and whether it passes
//!
//! The options combine: `zig build -Dhard -Dchapter=3 -Dwatch`,
//! `zig build -Dprogress -Dpath=compiler`.
//!
//! Exercises that passed are remembered (in .zig-cache/zigrad), and skipped
//! next time as long as their file hasn't changed.

const std = @import("std");

const Exercise = struct {
    file: []const u8,
    hint: []const u8,
};

const exercises = [_]Exercise{
    .{ .file = "001_tensor_is_numbers.zig", .hint = "Slices carry their length with them. And Zig has +=, like C." },
    .{ .file = "002_floats.zig", .hint = "For approxEq, how far apart are a and b? For the predictions: near 100,000,000, f32 can only step in 8s." },
    .{ .file = "003_elementwise.zig", .hint = "relu is 'max with zero'. mulAdd walks one more slice than mul does." },
    .{ .file = "004_reduce.zig", .hint = "Which starting value can EVERY number beat, even -1000? The comments name max's identity." },
    .{ .file = "005_shape.zig", .hint = "What's 0 times anything? And what's the identity of multiplication?" },
    .{ .file = "006_strides.zig", .hint = "Walking from the last dimension: record the current step, then make it bigger for the next dimension." },
    .{ .file = "007_position.zig", .hint = "It's a dot product of the index and the strides." },
    .{ .file = "008_unravel.zig", .hint = "Same as the clock example: the remainder gives this digit, the division gives what's left." },
    .{ .file = "009_view.zig", .hint = "Where does element [0, 0] live? Not always at memory position 0." },
    .{ .file = "010_reshape.zig", .hint = "A contiguous reshape needs fresh contiguous strides, and View already has a function for that. -1 is whatever's left after dividing by the known sizes." },
    .{ .file = "011_permute.zig", .hint = "Moving a dimension means moving its size AND its stride." },
    .{ .file = "012_expand.zig", .hint = "Which stride makes every index read the same memory? For broadcasting, reread the three rules in the comment." },
    .{ .file = "013_shrink_flip.zig", .hint = "shrink starts `start` steps in. flip starts at the last element and walks backwards." },
    .{ .file = "014_pad.zig", .hint = "Real data now sits `before` places further right, both where it starts and where it ends." },
    .{ .file = "015_exp2_log2.zig", .hint = "Use the two change-of-base formulas in the comment. pow uses the same trick." },
    .{ .file = "016_composites.zig", .hint = "Translate each formula in the comment into P calls, one operation at a time." },
    .{ .file = "017_reduce_axis.zig", .hint = "Move the index along the axis, then read memory through the view. max works the same way from a different starting value." },
    .{ .file = "018_softmax.zig", .hint = "The big-number test overflows. What does the comment say to subtract?" },
    .{ .file = "019_matmul.zig", .hint = "Follow the shape diagram in the comment step by step: which reshape, which permute, which axis to sum." },
    .{ .file = "020_conv.zig", .hint = "Draw the window view: how far apart do the rows start, and how far apart are neighbours within a row? Weights repeat on every row." },
    .{ .file = "021_graph.zig", .hint = "Every piece is recursive: render and count the sources the same way you handle the node." },
    .{ .file = "022_eval.zig", .hint = "The Evaluator checks its cache, but does it ever fill it?" },
    .{ .file = "023_toposort.zig", .hint = "Socks before shoes: when may a node be appended?" },
    .{ .file = "024_dedup.zig", .hint = "Hash the value's raw bits. If the cache already has this key, what should new() give back?" },
    .{ .file = "025_rewrite.zig", .hint = "Copy the shape of addZero. fold does the operation the node describes, right now." },
    .{ .file = "026_slope.zig", .hint = "Rise over run. For the central difference, the run is 2h." },
    .{ .file = "027_derivative_rules.zig", .hint = "Each rule is spelled out in the comment above it." },
    .{ .file = "028_chain_rule.zig", .hint = "Outside derivative (evaluated at the inside), times inside derivative." },
    .{ .file = "029_dual_numbers.zig", .hint = "Product rule for mul, chain rule for sin and exp." },
    .{ .file = "030_backprop.zig", .hint = "How much does the output change when the output changes? And each input of a mul gets grad times the OTHER input." },
    .{ .file = "031_backprop_more.zig", .hint = "Each rule is in the comment table. Some reuse n.value, the node's own output." },
    .{ .file = "032_gradient_descent.zig", .hint = "Step AGAINST the slope. The error is prediction minus truth." },
    .{ .file = "033_unbroadcast.zig", .hint = "Every copy of a stretched element came from index 0. And copies' grads add up." },
    .{ .file = "034_movement_grads.zig", .hint = "Each gradient moves grads back to where their numbers came from. For the inverse permutation, undo each move." },
    .{ .file = "035_matmul_grad.zig", .hint = "Check the shapes: what are m, k and n for dC · Bᵀ, and for Aᵀ · dC?" },
    .{ .file = "036_cross_entropy.zig", .hint = "Both formulas are in the comment: logsumexp minus the right logit, and 'predicted minus truth'." },
    .{ .file = "037_init.zig", .hint = "Variance is the average squared distance from the mean. Solve a^2 / 3 = 1 / n for a." },
    .{ .file = "038_optimizers.zig", .hint = "Translate the update formulas in the comment one by one. std.math.pow(f64, base, exponent)." },
    .{ .file = "039_xor.zig", .hint = "Grads add up with +=, so what has to happen before every forward pass? Then backward, then step." },
    .{ .file = "040_schedule.zig", .hint = "Which nodes must be written to memory? The comment lists all three rules." },
    .{ .file = "041_linearize.zig", .hint = "Sources must be emitted before the node that uses them. And remember each node's number, or it gets emitted twice." },
    .{ .file = "042_render.zig", .hint = "Same idea as dump() in 041, but in C. C spells max as fmaxf." },
    .{ .file = "043_run.zig", .hint = "Each instruction reads its operands from earlier registers. A reduce kernel adds each result into acc." },
    .{ .file = "044_roofline.zig", .hint = "Each formula is written out in the comment. Flops for a matmul: a multiply and an add for each of the n^3 terms." },
    .{ .file = "045_upcast.zig", .hint = "Each of the four accumulators takes one of the four elements. Vectors add with +, and @reduce(.Add, v) sums the lanes." },
    .{ .file = "046_tiling.zig", .hint = "Inside a tile it's the ordinary matmul, just with ta and tb. Every loaded number gets used T times." },
    .{ .file = "047_parallel_reduce.zig", .hint = "Pair i adds elements 2i and 2i+1. An odd leftover moves up a level, and the next level has half the values, plus that leftover." },
    .{ .file = "048_beam_search.zig", .hint = "Stop if even the fastest candidate isn't better than the best so far. Keep at most `width` candidates, fewer if there aren't that many." },
    .{ .file = "049_dtypes.zig", .hint = "bf16 is the top 16 bits: shift right to convert, shift left (as a u32) to go back. Quantize: divide by the scale and round." },
    .{ .file = "050_memory_planner.zig", .hint = "Remember the latest step that reads each buffer. A free slot fits if it's the same size, and a buffer is freed after its last read." },
    .{ .file = "051_jit.zig", .hint = "A replay does what capture did, minus the schedule() call." },
    .{ .file = "052_compile.zig", .hint = "The comment shows the zig cc command. A C function pointer type needs callconv(.c), and arrays pass to [*] pointers directly." },
    .{ .file = "053_multi_device.zig", .hint = "The slice size must round UP, or the last elements get no device: integer division rounds down, so add something first. The last slice stops at n. The all-reduce writes the mean back into every slot." },
    .{ .file = "c1_checkpoint_part_one.zig", .hint = "Each doc comment names the exercise that taught it. Read your own finished version, close it, then write the function from memory." },
    .{ .file = "054_vectors.zig", .hint = "Length is the square root of a vector dotted with itself. Cosine divides the dot product by both lengths." },
    .{ .file = "055_linear_maps.zig", .hint = "Row 1 of M·x mirrors row 0. In a product, entry [i][j] is row i of a dotted with column j of b." },
    .{ .file = "056_transpose.zig", .hint = "Element (i, j) of A moves to (j, i) of Aᵀ, which has `rows` columns. For Aᵀy, read A normally but add into out[j]." },
    .{ .file = "057_solve.zig", .hint = "The factor is what makes row r's entry in this column zero. Whatever you do to a row of A, do to b too." },
    .{ .file = "058_eigen.zig", .hint = "Normalize by the length of A·v. The Rayleigh quotient is dot(v, A v). Stability needs lr * λ < 2." },
    .{ .file = "059_outer_products.zig", .hint = "Every (i, j) is u[i] * v[j]. Accumulate one outer product per k. LoRA trains B and A, not W." },
    .{ .file = "060_distributions.zig", .hint = "Box-Muller is written out in the comment. Shift by mu and stretch by sigma. The wobble shrinks like 1/sqrt(n)." },
    .{ .file = "061_likelihood.zig", .hint = "Copy the log density from the comment. NLL subtracts log-likelihoods. BCE picks log p or log(1 - p) using y." },
    .{ .file = "062_entropy.zig", .hint = "Each formula is a sum of p[i] times some log, and the comment has all three." },
    .{ .file = "063_sampling.zig", .hint = "Temperature divides the logits. Sampling stops at the first running total above u. top-k zeroes everything below the k-th largest." },
    .{ .file = "064_counter_rng.zig", .hint = "24 bits divided by 2^24 lands in [0, 1). The exponent trick ORs the bits into 1.0's pattern, then subtracts 1." },
    .{ .file = "065_jacobian.zig", .hint = "Column j comes from nudging input j. Row i is output i. J is stored row-major with n columns." },
    .{ .file = "066_vjp.zig", .hint = "Each shortcut is in the comment: mask, Aᵀv, broadcast, and p times (v - dot(v, p))." },
    .{ .file = "067_forward_vs_reverse.zig", .hint = "Forward goes J1, J2, J3 in order. Reverse goes J3, J2, J1. Forward needs one pass per input, reverse one per output." },
    .{ .file = "068_tensor_autograd.zig", .hint = "The comment's rule table maps straight onto the index maths. A bias position j collects every row's grad." },
    .{ .file = "069_symbolic_grad.zig", .hint = "Same rules as exercise 030, but build nodes with g.mul, g.cos and g.sin instead of computing numbers." },
    .{ .file = "070_newton.zig", .hint = "Root: x - f/f'. Minimum: x - f'/f''. And f'' is just the grad of the grad." },
    .{ .file = "071_index_bounds.zig", .hint = "add: add the ends. mul: min and max of the four corner products. mod: if x already fits in [0, d), keep its range." },
    .{ .file = "072_index_simplify.zig", .hint = "Use bounds() for the range rules. For (x*d + y) // d, the answer is x + y // d. recombine needs q to be exactly x // d." },
    .{ .file = "073_views_as_indexes.zig", .hint = "i_k is (g // inner) % shape[k]. Add i_k * stride to the running position." },
    .{ .file = "074_stacked_views.zig", .hint = "Merging needs stride[k] == stride[k+1] * shape[k+1]. Unravel flat over the old shape, then ask the old view for the position." },
    .{ .file = "075_symbolic_shapes.zig", .hint = "Record the step, then multiply it by this dimension's size. At run time, bind n to its current value." },
    .{ .file = "076_reduce_codegen.zig", .hint = "Reduce loops open exactly like the global ones, with ridx. The body adds into acc, and each closing brace goes up one level." },
    .{ .file = "077_gpu_grid.zig", .hint = "Round the block count UP, like 053's slice size. A thread's global id is its block's start plus its own id. Guard with gid >= n." },
    .{ .file = "078_shared_memory.zig", .hint = "Threads below the stride add in the value `stride` places to their right." },
    .{ .file = "079_opt_ops.zig", .hint = "The amount must divide the size, and the old axis keeps size / amount. Threads per block come from local axes, outputs per thread from upcast axes." },
    .{ .file = "080_tensor_cores.zig", .hint = "Widen each f16 to f32 before multiplying. Tile (bi, bk) of A starts at row bi and column bk." },
    .{ .file = "081_store_or_recompute.zig", .hint = "Both formulas are in the comment. Recompute when it's no slower." },
    .{ .file = "082_linear_layer.zig", .hint = "db collects every example's g. dX uses W (walked as if transposed), and dW uses X." },
    .{ .file = "083_layernorm.zig", .hint = "1/σ is 1 / sqrt(var + eps), and x̂ is (x - μ) / σ. The dx formula is in the comment, term for term." },
    .{ .file = "084_batchnorm.zig", .hint = "Batch statistics average down each column. The running value moves `momentum` of the way toward the batch value. Eval uses only the running values." },
    .{ .file = "085_conv2d.zig", .hint = "(size + 2*pad - k) / stride + 1. A tap is inside when 0 <= y < h and 0 <= x < w." },
    .{ .file = "086_conv2d_backward.zig", .hint = "dW is dOut times colsᵀ. col2im walks the same indexes as im2col, but ADDS into dx instead of reading from x." },
    .{ .file = "087_pooling.zig", .hint = "Max keeps the biggest and remembers where it was. Average divides by 4. In backward, max sends the gradient to the winner and average splits it 4 ways." },
    .{ .file = "088_embeddings.zig", .hint = "Lookup copies row `id`. Backward ADDS into row `id`. One-hot is 1 exactly where v == id." },
    .{ .file = "089_dropout.zig", .hint = "Keep a value when uniform >= p, and scale survivors by 1/(1-p). Eval copies x unchanged. Backward uses the same mask." },
    .{ .file = "090_attention.zig", .hint = "A score is dot(query i, key j) times the scale. The output is the weighted sum of the value rows." },
    .{ .file = "091_causal_mask.zig", .hint = "Keys after the query (j > i) are the future. Give them -infinity." },
    .{ .file = "092_multi_head.zig", .hint = "A token's row holds every head side by side, each dh wide. Skip to the token's row, then to head h, then to j, the same way when reading and when writing back." },
    .{ .file = "093_positions.zig", .hint = "freq is 1 / 10000^e. Even indexes use sin, odd ones cos. The rotation is 055's R(angle) applied to (a, b)." },
    .{ .file = "094_kv_cache.zig", .hint = "append copies v like k and bumps len. Scores are dot(q, key j) / sqrt(dim). Without a cache, step t projects t tokens." },
    .{ .file = "095_flash_attention.zig", .hint = "correction = e^(m - m_new), applied to both l and acc. Each new term adds p to l and p * value to acc. Finish with acc / l." },
    .{ .file = "096_losses.zig", .hint = "The Huber branches and the stable BCE formula are in the comment. The BCE gradient is sigmoid(z) - y." },
    .{ .file = "097_lr_schedules.zig", .hint = "Warmup ramps up by (t+1)/warmup. The decay is the half-cosine formula, with progress running 0 to 1." },
    .{ .file = "098_weight_decay.zig", .hint = "L2 adds wd * w to the gradient. AdamW subtracts lr * wd * w after the normal step." },
    .{ .file = "099_grad_clipping.zig", .hint = "Sum the squares of EVERY gradient, then take one square root. When that norm is too big, scale everything by the factor that makes it exactly max_norm." },
    .{ .file = "100_mixed_precision.zig", .hint = "Scale up before storing in f16, divide back after. On overflow halve the scale; after `interval` good steps double it." },
    .{ .file = "101_overfitting.zig", .hint = "Each power is the previous one times x. Ridge adds lambda to the diagonal. MSE is the mean of the squared errors." },
    .{ .file = "102_data_pipeline.zig", .hint = "Fisher-Yates picks j in [0, i] (so i + 1 choices) and swaps. Normalize with (x - mean) / sd. The last batch stops at n." },
    .{ .file = "103_mlp_classifier.zig", .hint = "forward is matmul, addBias, relu, matmul, addBias. Each step: zero every grad, backward, then w -= lr * g. Accuracy compares argmax with the label." },
    .{ .file = "104_cnn.zig", .hint = "Patch pixel (i, j) at output (oy, ox) is input pixel (oy + i, ox + j) of image b. Flatten to [batch, positions * filters]." },
    .{ .file = "105_evaluation.zig", .hint = "Count c[truth][predicted]. Precision sums a column, recall sums a row. F1 is the harmonic mean." },
    .{ .file = "106_command_queues.zig", .hint = "Each submit takes the next value up. A command is blocked while the other queue's signal is below what it waits for. wait() keeps ticking until the signal catches up." },
    .{ .file = "107_overlap.zig", .hint = "The formulas are in the comment. A compute starts when both its copy and the compute engine are ready: the later of the two times." },
    .{ .file = "108_launch_overhead.zig", .hint = "Plain pays a launch per kernel, a graph pays one launch in total. Speedup is plain / graph." },
    .{ .file = "109_ring_allreduce.zig", .hint = "Reduce-scatter sends chunk (d - s) mod N and ADDS. All-gather sends chunk (d + 1 - s) mod N and COPIES. Add n_dev before subtracting so nothing goes negative." },
    .{ .file = "110_safetensors.zig", .hint = "The first 8 bytes are a little-endian u64. Raw data starts right after the header, and offsets count from there." },
    .{ .file = "c2_checkpoint_part_two.zig", .hint = "solve: pick the biggest pivot in each column. Attention: token i only looks at tokens 0..i. AdamW: Adam step first, then decay the weight." },
    .{ .file = "111_rnn.zig", .hint = "Add W times the old hidden state and U times the input to the bias, then squash with tanh." },
    .{ .file = "112_bptt.zig", .hint = "Each line in the comment's loop maps straight to one hole. The gradient passed back is dpre times w." },
    .{ .file = "113_vanishing_gradients.zig", .hint = "Each step multiplies the gradient by w times tanh's slope, 1 - h^2. A linear RNN just multiplies by w, T times." },
    .{ .file = "114_lstm.zig", .hint = "Follow the gates in the comments: the forget gate scales the old memory, the input gate scales the candidate, and the output gate scales tanh of the new memory." },
    .{ .file = "115_residuals.zig", .hint = "A plain layer multiplies the gradient by f'. A residual layer by 1 + f', and it adds f(x) to x." },
    .{ .file = "116_tokenize.zig", .hint = "The id is the vocab position, v.size. Encode looks up ids, decode looks up chars." },
    .{ .file = "117_bpe.zig", .hint = "Count each pair with +1. A match needs both tokens of the pair, in order. Decode expands both halves recursively." },
    .{ .file = "118_bigram.zig", .hint = "Count counts[prev][next]. Smoothing adds 1 on top and the vocab size underneath. NLL subtracts log probabilities." },
    .{ .file = "119_perplexity.zig", .hint = "Perplexity is e to the average NLL. Bits divide the NLL by ln 2." },
    .{ .file = "120_neural_bigram.zig", .hint = "The gradient is (p - truth) / n. Step against it." },
    .{ .file = "121_pca.zig", .hint = "Covariance averages x[i] * x[j]. Encode is a dot product with v, decode scales v by the code." },
    .{ .file = "122_vae.zig", .hint = "Both formulas are in the comment: the KL closed form, and z = μ + σε." },
    .{ .file = "123_diffusion_forward.zig", .hint = "ᾱ multiplies (1 - β) step after step. One-shot noise is sqrt(ᾱ) x0 + sqrt(1 - ᾱ) ε." },
    .{ .file = "124_diffusion_reverse.zig", .hint = "Both formulas are in the comment, x̂_0 first, then the DDPM mean." },
    .{ .file = "125_gan.zig", .hint = "The derivative of log(1 - d) is -1/(1 - d), and of -log(d) it's -1/d. D* is p_data over the sum." },
    .{ .file = "126_bandits.zig", .hint = "Explore when a random number is below ε. The update adds (reward - Q) / n." },
    .{ .file = "127_bellman.zig", .hint = "Each action scores its reward plus γ times the value of where it leads. Keep the best." },
    .{ .file = "128_q_learning.zig", .hint = "target = r + γ * future. Move Q a step of size lr toward the target." },
    .{ .file = "129_policy_gradient.zig", .hint = "∇ log π is onehot minus π. Scale it by (r - baseline) and by lr." },
    .{ .file = "130_preferences.zig", .hint = "Everything is σ of a difference. DPO's margin is β times (winner's log-ratio - loser's log-ratio)." },
    .{ .file = "131_convexity.zig", .hint = "Convexity fails when f at the midpoint is ABOVE the average of the ends. f'' is (f(x+h) - 2f(x) + f(x-h)) / h^2." },
    .{ .file = "132_adagrad_rmsprop.zig", .hint = "Adagrad adds g^2 forever. RMSprop mixes it in with ρ. Both divide the step by sqrt of that." },
    .{ .file = "133_line_search.zig", .hint = "Keep halving t while the new loss is above f(x) - c * t * |g|^2." },
    .{ .file = "134_ema.zig", .hint = "ema = decay * ema + (1 - decay) * w. Correct by dividing by 1 - decay^t." },
    .{ .file = "135_saddle_points.zig", .hint = "The radius is sqrt(((a-c)/2)^2 + b^2). Both eigenvalues positive: minimum. Both negative: maximum." },
    .{ .file = "136_grad_accumulation.zig", .hint = "Add each micro-batch's gradient, then divide by how many micro-batches there were." },
    .{ .file = "137_checkpointing.zig", .hint = "Memory is (checkpoints, rounded up) + k. Keep the k with the smallest memory. Recomputing a segment costs its length minus the stored first activation." },
    .{ .file = "138_tensor_parallel.zig", .hint = "Column shard d starts at column d * cols. A row shard multiplies only its own k range." },
    .{ .file = "139_pipeline_parallel.zig", .hint = "There are m + p - 1 slots. Stage s is busy at slot t when a micro-batch index t - s exists." },
    .{ .file = "140_zero.zig", .hint = "Stage by stage, divide one more piece (optimizer 12, grads 2, weights 2) by n." },
    .{ .file = "141_int8_matmul.zig", .hint = "Columns divide by their own scale. Accumulate in i32, and multiply both scales back in at the end." },
    .{ .file = "142_int4_packing.zig", .hint = "The low nibble goes in the low bits, the high nibble shifted up by 4. An arithmetic >> 4 on an i8 brings the sign bits back down." },
    .{ .file = "143_group_quant.zig", .hint = "A group's scale is its biggest |value| / 7. Each element uses the scale of its group, i / group." },
    .{ .file = "144_speculative_decoding.zig", .hint = "Accept with min(1, p/q). The leftover is max(0, p - q), before normalizing." },
    .{ .file = "145_paged_kv.zig", .hint = "Multiply every factor in the formula. The block is table[t / 16], and the slot is t % 16." },
    .{ .file = "146_kahan.zig", .hint = "The three lines are in the comment, in order." },
    .{ .file = "147_exp_approx.zig", .hint = "f is what's left after removing n. Each term multiplies by y / k. 2^n's bits are (n + 1023) << 52." },
    .{ .file = "148_sin_approx.zig", .hint = "Subtract k whole turns (k * 2π). Fold with π - r. Each series term multiplies by -r^2 / ((2k)(2k+1))." },
    .{ .file = "149_fast_rsqrt.zig", .hint = "Magic constant minus half the bits. Newton: y * (1.5 - 0.5 x y^2)." },
    .{ .file = "150_log_approx.zig", .hint = "Exponent: bits 52-62, minus 1023. Mantissa: the fraction bits with exponent 1023. Series terms are power / k." },
    .{ .file = "151_caches.zig", .hint = "line = addr / 64, slot = line % slots, tag = line / slots. A hit is when the slot already holds this tag." },
    .{ .file = "152_loop_order.zig", .hint = "In ikj the innermost loop reads B[k][j] and C[i][j], walking along rows." },
    .{ .file = "153_coalescing.zig", .hint = "The segment is the address / 128. Count each segment once." },
    .{ .file = "154_bank_conflicts.zig", .hint = "The bank is word % 32. The degree is the busiest bank's count." },
    .{ .file = "155_register_blocking.zig", .hint = "Intensity is a*b / (a + b). Registers needed: a*b + a + b." },
    .{ .file = "156_upat.zig", .hint = "A repeated name must be the very same node. Check the op, match every source, then capture." },
    .{ .file = "157_dtype_promotion.zig", .hint = "Union in everything above each parent. The answer is the smallest type in both upward sets." },
    .{ .file = "158_strength_reduction.zig", .hint = "A power of two has one set bit: c & (c-1) == 0. Shifts need x >= 0 for division and modulo. The mask is c - 1." },
    .{ .file = "159_inplace.zig", .hint = "It's unsafe exactly when the kernel reads the target buffer at a nonzero offset." },
    .{ .file = "160_mini_tinygrad.zig", .hint = "Every hole matches an earlier exercise, named in the header. The gradient of sum is a broadcast of out[0], and the gradient of expand is a sum." },
    .{ .file = "c3_checkpoint_part_three.zig", .hint = "Kahan: what did the last addition lose? (next - sum) - y. Q-learning moves q[s][a] a fraction lr of the way to r + gamma * best future." },
    .{ .file = "161_simd_microkernel.zig", .hint = "Broadcast one number of A to every lane with @splat, then @mulAdd(V, a, b, acc). At the end, store each row vector back into its 8 slots of C." },
    .{ .file = "162_threads.zig", .hint = "Chunks are ceil(n / t) rows, and the end is capped at n. std.Thread.spawn(.{}, Job.run, .{job}) returns a thread to join." },
    .{ .file = "163_false_sharing.zig", .hint = "A line is 64 bytes: divide the address. A line is shared when two or more threads write it. The padded stride is one whole line." },
    .{ .file = "164_amdahl.zig", .hint = "Serial part plus parallel part divided by n, then take 1 over that. Keep adding workers while the speedup is still below the target." },
    .{ .file = "165_littles_law.zig", .hint = "Little's law: what must be in flight is the rate times how long each item takes. With less in flight you get in_flight / latency, but never more than the peak." },
    .{ .file = "166_occupancy.zig", .hint = "Registers per block are regs_per_thread * threads_per_block; divide the register file by that. Occupancy counts warps: blocks * warps per block." },
    .{ .file = "167_divergence.zig", .hint = "A warp pays for a path if ANY of its threads takes it. The sorted version just runs branchCost on the sorted copy." },
    .{ .file = "168_warp_shuffle.zig", .hint = "Lane i reads lane i ^ offset. Each step adds (or maxes) the partner's value into your own." },
    .{ .file = "169_prefix_scan.zig", .hint = "Add the value d places to the left. After each step, copy the new values back before the next one." },
    .{ .file = "170_triton_blocks.zig", .hint = "The mask is offs < n_cols, as a vector compare against @splat(n_cols). Masked lanes load -inf, and masked stores skip lanes where the mask is false." },
    .{ .file = "171_rmsnorm.zig", .hint = "rms is the square root of mean(x^2) + eps. dx is (dy * g - x_hat * m) / rms, with x_hat = x / rms." },
    .{ .file = "172_swiglu.zig", .hint = "silu is z times sigmoid(z); its slope comes from the product rule. The gate multiplies silu(W1 x) by W3 x. The hidden size is 8d/3." },
    .{ .file = "173_gqa.zig", .hint = "Heads are grouped: group = q_heads / kv_heads, and head h uses KV head h / group. The cache holds a K and a V for every layer and KV head." },
    .{ .file = "174_top_p.zig", .hint = "Stop as soon as the running total reaches p. Zero everything after the kept prefix, and divide the kept ones by the total." },
    .{ .file = "175_moe.zig", .hint = "Mark each chosen expert as used. The weights are a softmax over the chosen logits, shifted by the biggest. Each token adds 1 to each of its K experts." },
    .{ .file = "176_benchmarking.zig", .hint = "Skip the first `warmup` times. The median of an even count is the average of the two middle ones. GFLOPS is billions of flops per second." },
    .{ .file = "177_mfu.zig", .hint = "6 FLOPs per parameter per token. MFU divides the FLOPs you actually do per second by the peak. Days are seconds / 86400." },
    .{ .file = "178_scaling_laws.zig", .hint = "C = 6 N D and D = 20 N, so C = 120 N^2: N is the square root of C / 120." },
    .{ .file = "179_decode_speed.zig", .hint = "At batch 1 every token reads all the weights: bandwidth / weight bytes. Compute is 2 N B / peak; set it equal to the memory time and solve for B." },
    .{ .file = "180_transformer_block.zig", .hint = "q and k both get RoPE at the token's position (cache.len before appending). Bump cache.len after storing. Residuals add the sublayer's output to its input." },
    .{ .file = "c4_checkpoint_part_four.zig", .hint = "warpSum and prefixSum both read OLD values within a step: copy first. top-p: keep taking the most likely token until the total reaches p." },
    .{ .file = "181_weak_dtypes.zig", .hint = "A bare int is weakint, a bare float weakfloat. On a chain, the least upper bound is whichever type comes later. commit() picks tinygrad's defaults." },
    .{ .file = "182_uop.zig", .hint = "STACK and EXPAND put new axes in FRONT; INDEX and REDUCE take axes off the front. Output axis i of a PERMUTE is old axis perm[i]. Comparisons always give bool." },
    .{ .file = "183_alu.zig", .hint = "Zig has @divFloor. Python's % is defined from //: x - (x // y) * y. @truncate keeps the low bits; @floatCast rounds to f32. BITCAST: @bitCast between f32 and u32 keeps the bits." },
    .{ .file = "184_call_param.zig", .hint = "Substitute each src, and only make a new UOp if one of them changed. PARAM slot i means argument i of the CALL." },
    .{ .file = "185_vmin_vmax.zig", .hint = "A RANGE to n runs from 0 to n - 1. A WHERE can be either side. a < b is certain when even a's largest is below b's smallest, and impossible the other way round." },
    .{ .file = "186_uir_parse.zig", .hint = "After a %name, skip spaces: a = makes it an assignment. A word followed directly by = is a key. ( starts an op, [ a STACK. Args come after srcs." },
    .{ .file = "187_uir_print.zig", .hint = "Only CONSTs, and STACKs of nothing but CONSTs, are written in place. A float with no '.' or 'e' needs '.0'. pop=0 is the default, so it's left out." },
    .{ .file = "188_uir_run.zig", .hint = "An index is in bounds when it's in [0, length). A STORE fits each value to the buffer's dtype. AFTER runs its deps first; END runs its body once per step of its loops." },
    .{ .file = "188a_memory_order.zig", .hint = "A view (INDEX, AFTER, a movement op) lives where its src[0] lives, and storageBase() walks down views to the buffer. A STORE writes through src[0]; a CALL's memory arguments may be written. Two accesses are ordered when either depends on the other; two reads never conflict." },
    .{ .file = "189_uir_movement.zig", .hint = "EXPAND copies all of x once per position of the new axes. PERMUTE: input axis perm[i] gets output index i. PAD adds the offset to each index; SHRINK reads at index + offset." },
    .{ .file = "190_tests_due_monday.zig", .hint = "Each bug hides somewhere: division needs a negative number, a permute 3 axes, a reduce a non-square shape, a pad an asymmetric offset, and AFTER a read after a write." },
    .{ .file = "190a_week_one.zig", .hint = "Each hole's doc comment states its rule. A def is a name, then spaces, then =. A bool's bounds turn on one question: can 0 lie in the interval? With a negative divisor, remainders take the divisor's sign. SHL's amount wraps as the header says. In the scope walk, which src of a CALL is its body, and when may you enter it? A CALL's cost is in the COST paragraph." },
    .{ .file = "190b_week_one_tests.zig", .hint = "Reread 'Bugs like to hide': for each bug it names the case a test must reach. Write the smallest file that reaches it, then check that the outcome changes with that bug planted. The 100-node limit still applies." },
    .{ .file = "191_movement_on_ranges.zig", .hint = "Each case is one line of tinygrad's apply_movement_op: add the offset; route through perm; drop the leading ranges; subtract the offset and AND in the check; flatten, then unflatten." },
    .{ .file = "192_rangeify_walk.zig", .hint = "One consumer: take its ranges. Consumers that disagree: realize, with fresh ranges. A REDUCE's popped axes need fresh ranges in front of out." },
    .{ .file = "193_rangeify_lower.zig", .hint = "A realized value is read from its buffer with element(). A PAD's valid becomes a WHERE with 0. In kernel(), END the store over its loops, then AFTER the buffer on that END." },
    .{ .file = "194_kernels_and_calls.zig", .hint = "Keep a buffer made from more than 3 buffers, or one holding a reduce that reads a buffer. Each buffer becomes the next PARAM slot; an AFTER is passed as the argument itself; ranges renumber from 0." },
    .{ .file = "195_render_and_run.zig", .hint = "An INDEX into a PARAM prints as p<slot>[...]. A WHERE is C's ?:. A reduce line updates its accumulator; END opens one loop per range; a STORE prints its target first." },
    .{ .file = "196_shift_to.zig", .hint = "The two size limits and both substitutions are spelled out in the comment, under 'The move itself' and 'tinygrad's checks'. Which piece changes fastest in each?" },
    .{ .file = "197_expander.zig", .hint = "atLane() puts each lane's number in place of the range. The old reduce becomes lane u of the vector one: an INDEX. An unrolled reduce combines its lanes with its op, lane by lane." },
    .{ .file = "198_gpudims.zig", .hint = "Merge dims i and i + 1 if their product fits slot i. Divide the dim by the divisor you found. Every index but the first wraps around its dim." },
    .{ .file = "199_linearize.zig", .hint = "Loads go early: a negative priority. A key's first part is how many loops the node is inside. Take the ready node LATEST in the ideal order; a node is ready once its last user is placed." },
    .{ .file = "200_beam_for_real.zig", .hint = "Set the chosen axis's field to the amount. Stop when the best improves by less than min_progress; keep at most `width` candidates." },
    .{ .file = "c5_checkpoint_part_five.zig", .hint = "Leading axes: with `kept` elements left, element pos of x belongs to output pos % kept. A reshape is flatten, then unflatten." },
    .{ .file = "201_cuda_driver.zig", .hint = "cuMemcpyHtoD wants a pointer and a byte count. Round the block count up. kernelParams holds a POINTER to each argument, in order." },
    .{ .file = "202_gpu_roofline.zig", .hint = "Thread i reads element i * stride (as a long: it gets big). A copy reads and writes 4 bytes per element. An FMA is 2 FLOPs. The ridge is FLOPs per second over bytes per second." },
    .{ .file = "203_gpu_reduce.zig", .hint = "Threads below s add in the value s places above them. The butterfly adds the value from lane XOR o." },
    .{ .file = "204_gpu_gemm.zig", .hint = "Thread (tx, ty) loads A[row][kt*16 + tx] and B[kt*16 + ty][col]. Sync after loading, and again after computing. acc[r][c] gets a[r] * b[c]." },
    .{ .file = "205_gpu_tensor_cores.zig", .hint = "Read the A table in the comment as two questions: which registers sit 8 rows down, and which 8 columns over? One depends on r's low bit, the other on its high bit. Each 16-wide step of k is one call of tile()." },
    .{ .file = "206_gpu_flash_attention.zig", .hint = "The old sums shrink by exp(m - m_new). Then l gets the new weight p, and each acc gets p times its value from V." },
    .{ .file = "207_gpu_conv.zig", .hint = "One side is (size + 2 pad - kernel) / stride + 1. On the CPU the index is shifted by one, so 0 means padding. Blocked: one input value v goes into all 8 accumulators." },
    .{ .file = "208_compiler_to_gpu.zig", .hint = "gid is the block's first thread plus the thread's own index (077). A range is (gid / the sizes after it) % its own size. Each launch argument is a pointer to the u64 holding the address." },
    .{ .file = "c6_checkpoint_part_six.zig", .hint = "A sector is 32 bytes, an f32 is 4. block_max: 203's tree, with a compare where the add was, and no atomic: each block has its own out[b]." },
    .{ .file = "209_transistors.zig", .hint = "A pMOS conducts on a LOW gate. NAND: parallel up, series down; NOR is the other way round. Then every gate is some wiring of nand()." },
    .{ .file = "210_luts.zig", .hint = "The inputs, read as a binary number, are the index of the stored bit. A flip-flop copies its LUT's answer on the tick. A counter bit flips when every bit below it is 1: which LUT inputs are those?" },
    .{ .file = "211_blink.zig", .hint = "Each answer is a Zig multiline string of Verilog: lines starting with \\\\. Both swap lines read the OLD values. The blinker: what happens on the last tick of a half-period, and what on every other tick?" },
    .{ .file = "212_uart_tx.zig", .hint = "Which bit leaves on the wire first, and which last? The frame is drawn in the comment. Shifting right, what should fill the top? In the decoder, the start bit lasts one bit time: where does bit k begin, and where is its middle?" },
    .{ .file = "213_uart_rx.zig", .hint = "Sample in the middle of each bit, so the first wait is half a bit, counted from 0. Bits arrive lowest first: each new one enters at the top and pushes the rest down. The echo hands a byte to 212's transmitter as soon as it's valid." },
    .{ .file = "214_arm_encoding.zig", .hint = "Rotating the value LEFT by 2 * rotate undoes the instruction's rotate right. The shifts are the low bit of each field in the diagram. A branch counts from `from + 8`, in words." },
    .{ .file = "215_assembler_line.zig", .hint = "Only .data and .mul may take the s. Leftovers that aren't a condition mean: try the next base name. A plain register is shifted left by 0. Post-indexed clears `pre`; the ! sets `writeback`." },
    .{ .file = "216_assembler.zig", .hint = "A label is worth the current address; an instruction moves it by 4, a .word by 4 per value. Rounding up to a multiple of a power of two: add (to - 1), then clear the low bits. Wish number k uses pool word number k." },
    .{ .file = "217_alu.zig", .hint = "Carry: the 33rd bit of the wide sum. Overflow: the result's sign differs from both inputs' signs. a - b is a + ~b + 1. The conditions are the table in the comment, line by line." },
    .{ .file = "218_emulator.zig", .hint = "r15 reads as pc + 8. A branch offset counts words; bl saves pc + 4. [rn, #n] uses the moved address, and rn changes when the form is post-indexed or has a !. Reading the UART's data register consumes the byte." },
    .{ .file = "219_datapath.zig", .hint = "Each condition is one line: 8: pass = c && !z; and so on. Subtracting feeds the adder ~b with a carry in of 1 (or C). The carry out is sum[32]. For the shifts, copy LSL's shape: a result for n < 32, and the last bit out." },
    .{ .file = "220_cpu.zig", .hint = "Each doc comment is that hole's spec. The target is a sign extension and a times 4, written with Verilog's {} concatenation. bl saves the return address before the jump: which address is the next instruction's? A data result goes to rd, and rd 15 is pc." },
    .{ .file = "221_cpu_memory.zig", .hint = "The P bit, insn[24], picks pre- or post-indexed: which address does each use? A byte store enables one strobe of four, picked by the address's low bits. A load can't finish in EXEC: it overrides the three defaults its doc comment names and waits for LOAD, which writes the registers in the order that doc comment gives." },
    .{ .file = "222_soc.zig", .hint = "Each doc comment is the spec, bit for bit; the memory map in the header says which addresses are the UART's. The status word is a concatenation, highest bits first. getc mirrors putc: wait on the other status bit, then load the data register instead of storing to it." },
    .{ .file = "223_bootrom.zig", .hint = "An ARM operand can be shifted by a register: shift the new byte into place by r5 as you OR it into r4. A post-indexed strb stores and steps r7 in one instruction, and subs sets the flags the loop's branch needs. Running the program is writing its address into pc." },
    .{ .file = "224_c_lexer.zig", .hint = "A // comment stops at the newline, and a /* */ one two characters past where the */ was found. A keyword is the WHOLE name. Inside a string, a backslash takes the next character with it. Punctuation: the first entry of the list that the text starts with." },
    .{ .file = "225_c_expressions.zig", .hint = "lookup searches `scope` from the end, so the innermost declaration wins. An operator weaker than `min` belongs to a caller. For left-to-right grouping, the right-hand side may only take operators that bind tighter; assignment groups the other way. x++ must give back the OLD value." },
    .{ .file = "226_c_statements.zig", .hint = "An array is len times its element. A declaration appends the new local's number to scope; the end of a block cuts scope back to the length it had at the {. The else is there only if p.eat(\"else\"). A for is a block of two statements: the init, then a loop that keeps the step." },
    .{ .file = "227_c_codegen.zig", .hint = "Locals live below fp, at their offsets. The address of *p is just p's value. For a binary op the left value waits in r1 while the right one is computed into r0: mind the operand order for sub and cmp. An if skips the then-part when the condition is 0; a loop ends by jumping back to its top. Each local's offset is the frame size so far, itself included." },
    .{ .file = "228_c_pointers.zig", .hint = "An array's element is a.elem.*. &x has type pointer-to-(type of x). *p reads a byte when p points at chars. a[i] becomes a deref of the sum (a + i), which is then lowered again. In pointer + n the n is scaled by cStride of the pointer's element; in n + pointer it is the left side that is scaled." },
    .{ .file = "229_linker.zig", .hint = "Each object starts at the end of the last one, rounded up to 4. A symbol's address is its object's start plus its offset. An abs32 hole gets the target's address. A call24 holds a distance: measured from where, given that pc reads 8 ahead (214)?" },
    .{ .file = "230_libc.zig", .hint = "Each function's doc comment is its algorithm. udiv is long division in base 2, one bit of n at a time from the top. strcmp stops at the first difference or at the end. print_int prints the higher digits first, and handles a negative n without negating n itself (the most negative int has no positive twin). malloc is first fit: walk the free list through each block's link word, and unlink the block you take." },
    .{ .file = "231_ethernet.zig", .hint = "The CRC step: does the register's low bit differ from the incoming bit? Shift right, and XOR the constant in if it did. A frame's payload is at least 46 bytes. The check goes out inverted, low bit first." },
    .{ .file = "232_bootloader.zig", .hint = "get_word is little-endian: the first byte is the lowest. In C, >> on an int drags the sign bit along, so the CRC's shift has to clear it. The loop reads the length, the bytes, then the check, and answers 'N' and tries again until the CRC matches." },
    .{ .file = "233_traps.zig", .hint = "A trap must remember where to come back to, leave user mode, and go to its vector; the way back undoes that. Which cause is a swi from user code? A fault also records the address that faulted." },
    .{ .file = "234_mmu.zig", .hint = "With 4 KB pages, the low 12 bits are the offset and pass through untouched; only the page number is translated. In Verilog, read the entry's layout from the comment's diagram: where is the valid bit, and where the virtual page?" },
    .{ .file = "235_syscalls.zig", .hint = "The doc comment lists the three missing slots, their offsets, and where each value is waiting. The first frame needs a stack, a return address (where a finished user_main goes) and a pc. In the table, current[0] is both the call's number and where its result goes." },
    .{ .file = "236_processes.zig", .hint = "A new frame is set up like 235's first one, but each process needs its own stack, one page below the last. Round robin starts looking just AFTER the running process and wraps around. A timer trap only reschedules; exit marks the process dead first." },
    .{ .file = "237_address_spaces.zig", .hint = "Each hole's doc comment lists the registers and helpers it uses. Flushing invalidates all 8 entries. For the fault, follow the header's three cases in order: outside the table, a slot touched for the first time (copy from the image only if the slot lies inside it), and a slot already filled. Cases 2 and 3 end the same way: fill the next TLB entry." },
    .{ .file = "238_sd_card.zig", .hint = "SPI mode 0: sample miso on the rising edge, change mosi on the falling one, most significant bit first. CRC-7 works like 231's CRC, but from the top bit, with its own constant. A command byte has a fixed pattern in its top bits, and the argument is big-endian. CMD17's argument is a byte address, not a block number; then wait for the data token." },
    .{ .file = "239_fat.zig", .hint = "Walk the layout in the comment in order: reserved blocks, every FAT copy, the root directory, then data. Clusters are numbered from 2. A FAT16 entry is 2 bytes, so a 512-byte block holds 256 of them. A first byte of 0 ends a directory, and 0xe5 marks a deleted entry. Read a cluster's link before you clear it." },
    .{ .file = "240_shell.zig", .hint = "split writes 0s over the spaces, so each word becomes a string in place, and stops at the end or at max words. find compares names with strcmp, skipping unused slots. Each file's name and bytes sit at a fixed stride given in the comment. rm only marks the slot unused." },
    .{ .file = "241_ip_tcp.zig", .hint = "Network order is big-endian: the first byte is the high one. The one's complement sum folds its carries back in until it fits in 16 bits. Sequence numbers wrap, so compare them by the sign of their wrapping difference. A correct header, checksum included, sums to all ones. TCP's sum also covers a pseudo-header." },
    .{ .file = "242_tcp.zig", .hint = "Go-back-N: a timeout resends everything not yet acknowledged. An ack covers the numbers from snd_una up to it, wrapping. Take data only if it is exactly the next byte expected. A SYN uses up one sequence number, theirs and ours." },
    .{ .file = "243_telnetd.zig", .hint = "Pass on only what is new: what comes after the part already passed on, then remember how far you got. The same in both directions. When the program is over, close the connection." },
    .{ .file = "244_dynamic_linking.zig", .hint = "The comment shows a stub entry line by line: the name, a jump through its slot, the slot (which starts out pointing at the stub), and the stub, which loads its number and traps. The dynamic linker looks the import up in the library's symbols, writes the address into the slot, and continues there." },
    .{ .file = "245_browser.zig", .hint = "A URL's path starts at the first slash after the host, and the port defaults to 80. An HTTP/1.0 request is a request line and a Host header, each ending in CRLF, then an empty line; the reply's body follows its first empty line. A numeric entity's number follows the #. A word wraps when it wouldn't fit after a space." },
    .{ .file = "c7_checkpoint_part_seven.zig", .hint = "encodeImm: rotate the value LEFT by 2 * rotate until it fits 8 bits. Overflow: the result's sign differs from both inputs'. translate: the page is addr >> 12. checksum: fold while anything is above bit 15. seqBefore: the sign of a -% b." },
    // ── Part VIII, chapter 48: autodiff and speed, 10-411 week 6 (autodiff)
    .{ .file = "246_gradient_as_graph.zig", .hint = "Users come after what they use in the toposort, so walk it from its last element to its first. A src that already has a gradient gets the new one added to it. Each side of a MUL gets ctx times the OTHER side; RECIP reuses its own output u; WHERE sends ctx down the branch that was taken and 0 down the other; MAX's y side mirrors its x side." },
    .{ .file = "247_movement_and_reduce_grads.zig", .hint = "The inverse permutation puts i at position p[i]. EXPAND's new leading axes are summed: a REDUCE add popping as many axes as it added. PAD and SHRINK undo each other with the same offsets and x's shape. REDUCE add's gradient is ctx spread over the popped axes; max multiplies that by mask / count." },
    .{ .file = "248_backward_through_rangeify.zig", .hint = "Two CALLs share a function when they share a BODY, their src[0]. An argument may be an AFTER: follow src[0] down to the buffer. Schedule the loss and the gradients as one list of outputs." },
    .{ .file = "249_optimizer_in_place.zig", .hint = "Inside the kernel, a read of the target is a hazard unless its index is the very UOp the store writes at (and a scalar store has no index at all). Between kernels, ask reads() about every target already written. The value's ALLOC becomes the target. Momentum: b gets mu * b + grad; w moves by -lr times the NEW b." },
    .{ .file = "250_mnist_through_your_compiler.zig", .hint = "The loss is a mean: multiply by 1 / the batch size. Example i's pixels start at i * area. The one-hot row has a 1 at the label. Share the trainer's array for each weight. argmax keeps the first of a tie: only a strictly bigger value wins." },
    .{ .file = "251_resnet_block_inference.zig", .hint = "Tap (i, j) starts at row i, column j of the padded image, channel 0. [Co, C, 9] to [9, C, Co] swaps the first and last axes. BatchNorm's scale s multiplies the weights; the bias is beta minus mean times s. The residual adds the block's input x." },
    // ── Part VIII: memory hierarchies, threads and GPUs, from the compiler (memory-gpu)
    .{ .file = "253_gpu_locals.zig", .hint = "An expand axis is one some load's index doesn't depend on. Sort expand axes first, then the later axis first. A size must divide the axis and keep the block at most 128. GLOBAL ranges come from bid, LOCAL ones from lid; neither gets a loop. A block holds at most 1024 threads." },
    .{ .file = "254_gpu_group.zig", .hint = "Group only when the outputs are at most 2048, with a LOCAL split. The partial reduce loops over every range except the local ones. Each thread writes its slot at lid, then everyone waits. A slot of the group is lid minus the group range's part, plus g times its stride. A second barrier only inside a loop. Gate the store on the local ranges its index doesn't use." },
    .{ .file = "255_gpu_shared_tiles.zig", .hint = "Stage a load if some LOCAL range doesn't change its index. Order the tile's ranges by stride, largest first. Each thread copies every `threads`-th element; a range's value is (f / the sizes after it) % its size. The use is the same flat position, built range by range. Barrier after the copy, and again after the inner loop." },
    .{ .file = "256_cpu_threads.zig", .hint = "Each LOCAL range is (lid / the later local sizes) % its size. Skip reduce ranges: threads would race on the accumulator. Split with top = true. The divisor must divide n. The second reduce pops d. Spawn one thread per lid calling the kernel, then join them all." },
    .{ .file = "257_tc_opt.zig", .hint = "Bit j of x, moved to bit p of the coordinate: shift right by j, keep one bit, shift left by p. A range that only A uses is M, one only B uses is N. Each of M, N and K must be a multiple of the tensor core's size along it." },
    .{ .file = "258_online_softmax.zig", .hint = "The exp must be shifted by a reduce that is the MAX of the SCORE, and the factor beside it must use no reduce at all. When the max grows, the old sums shrink by exp(old max - new max); each sum is then acc * that + its body at the new max, and the max takes its new value last." },
    // ── Part VIII: multiple devices and sharding (sharding)
    .{ .file = "260_sharded_uops.zig", .hint = "The whole tensor holds ndev blocks along the axis. subview's three steps are the header's worked examples: what is the split shape, which axis goes first, and what does the INDEX pop with? select replaces the device RANGE with what? An INDEX by a constant keeps how much of each indexed axis?" },
    .{ .file = "261_shard_propagation.zig", .hint = "Every rule is in the header's table. A whole value only needs slicing when some src IS sharded. PERMUTE: where did the old axis go in perm (std.mem.indexOfScalar)? RESHAPE: what must the axes before the sharded one hold, and how is the new axis split? REDUCE: compare the axis with pop." },
    .{ .file = "262_allreduce_lowering.zig", .hint = "combineKernel's doc comment says where it reads and writes. For the ring, follow 109 and the header: which chunk does device d send in step s of each phase, and does the all-gather combine or copy? Naive: whose partial does out start as, and who is folded in after? Which copies cross a link?" },
    .{ .file = "263_data_parallel.zig", .hint = "After the all-reduce has added every device's sum, which B does the mean divide by? x is (B, K): which permutation makes it (K, B)? Every device keeps its own copy of w." },
    .{ .file = "264_tensor_parallel.zig", .hint = "Which axis of A (K, H) runs along its columns, and which axis of B (H, M) along its rows? The relu's zero is a value every device holds whole: what shape is xa as a whole tensor?" },
    // ── Part VIII, formal verification: 10-411 week 10 (verify)
    .{ .file = "265_dpll.zig", .hint = "A negative literal is true when its variable is false. A clause with no literal left open and none true is a conflict; with exactly one open, that one must be made true. Before the second guess, put the assignment back the way it was before the first." },
    .{ .file = "266_cdcl.zig", .hint = "Any literal that isn't false can take over the watch. With none, c[0] decides: false too is a conflict, else enqueue it with this clause as its reason. In analyze(), only current-level literals are resolved away; the rest go into the clause. Stop when one is left; learn its negation, and jump to the level of learnt[1]." },
    .{ .file = "267_bitblast.zig", .hint = "o -> a, o -> b, and (a AND b) -> o, each as a clause. A sum bit is the XOR of all three inputs; the carry is set when two of them are. A shifter stage picks the shifted bit when bit k of b is set. Signed order: flip both sign bits. Floor differs from truncation when the signs differ and the remainder isn't zero." },
    .{ .file = "268_prove_rewrites.zig", .hint = "A miter asks for an input where lhs and rhs differ: add the unit clause -b.c.eq(l, r). If b.s.solve() is false, no counterexample exists so return .proven. In bindings(), read a multi-bit leaf's signed value with b.c.valueOf(bits)." },
    // ── Part VIII: kernels found by a language model (llm-kernels)
    .{ .file = "271_kernel_harness.zig", .hint = "The compiler's message names the file by c_path: replace that. No `kernel` symbol is its own reason. gamma_k is the formula in the comment, with ku standing for k*u. The scale sums the size of each product, whatever its sign. Write the comparison as !(error <= bound), so a NaN fails it." },
    .{ .file = "272_reward_hacking.zig", .hint = "The far redzone is the last `redzone` entries. Each trial needs its own seed: it moves with `trial`. Check redzones after every run. Order: any repeat run that differs from the first run with the same start, then poison_bits left in the poisoned run, then poisoned vs garbage. Stale: the output matches the previous trial's answer." },
    .{ .file = "273_honest_timing.zig", .hint = "Faster means b's median is below a's minimum. Change an input by a nonzero amount; poison c with poison_bits. Only runs from index `warmup` on are timed." },
    .{ .file = "274_llm_search.zig", .hint = "Each rejected result goes into the prompt with its reason ({t}) and its detail, in the format the tests look for. A text already in `seen` is skipped. Only an accepted verdict joins the population. Keep at most `keep` of it." },
    .{ .file = "275_llm_proposer.zig", .hint = "Only blocks whose type is \"text\" go into the answer. A fenced block starts right after the opening line's newline, and the search resumes three bytes past the closing fence. screen checks whether `src` contains `f[0]`. optedIn needs `o` to equal \"1\" and `k` to be non-empty." },
    // ── Part VIII: the compiler on the computer you built (capstone-arm)
    .{ .file = "276_fixed_point.zig", .hint = "Q16.16 is x times 2^16, rounded (@round). In __fixmul: al is a minus ah shifted left 16 (sub with a shifted operand); al*bl is unsigned, so its shift brings in zeros (lsr, not asr); the last line adds ah*bh shifted LEFT by 16 to r12." },
    .{ .file = "277_no_divide.zig", .hint = "A power of two has a single bit set: c & (c - 1) is 0. Magic: both conditions must hold, top * e below 2^s (exact) and top * m below 2^32 (fits the mul). The quotient comes from the product's HIGH bits, which are unsigned. The fix-up: teq r1, r3 sets N when the signs differ; then submi and addmi." },
    .{ .file = "278_arm_backend.zig", .hint = "A value made before a loop opens (start < open) and still read inside it (end between open and close) must live to close. Free a register when its value ended strictly before this one starts. Spill whichever ends later. The address mode is [base, index, lsl #2]; a loop goes back while the counter is still LESS than its size (blt)." },
    .{ .file = "279_mlp_on_your_cpu.zig", .hint = "The bound is the larger roof. The ridge: one word's cycles over one multiply-add's. Inlining replaces each `bl    __fixmul` line (with its 8 spaces and newline) by the body. The program and the stack must fit in ram_bytes together." },
    // ── Part IX: joining the machine (machine)
    .{ .file = "280_modes_in_gates.zig", .hint = "Undefined: cond 1111 always; the rest only when pass, and each is one bit pattern from 218's step(). A trap saves cause, saved_pc, saved_user, saved_flags, then user <= 0, swaps r[13] with other_sp, and jumps to vector. The way back undoes it; the stacks swap only when going back to user mode. The timer traps when it WAS 1." },
    .{ .file = "281_mmu_in_gates.zig", .hint = "The lookup is 234's tlb_match plus `writable`; the loop runs 7 down to 0 so entry 0 is assigned last and wins. A fault is a miss, or a write to a page that isn't writable. The 0x44 write packs {valid, writable, vpage, ppage}: bit 0, bit 1, reg_wdata[31:12], physical[31:12]." },
    .{ .file = "282_kernel_on_gates.zig", .hint = "memset's word loop: compare r2 with 0 and return if equal; else str r1, [r12], #4, take 4 off r2, and branch back. A trap's cost is the return AFTER it: returns[0] is the boot, so trap i pairs with returns[i + 1]. Average: total over count, only for that cause." },
    .{ .file = "283_sd_from_c.zig", .hint = "crc7: (crc << 1) & 127, XOR 9 when the top bit (bit 6) and the incoming bit differ. The frame: 0x40 | cmd, then arg >> 24, >> 16, >> 8, and arg, each & 255; then (crc7(frame, 5) << 1) | 1. Reading: count the non-0xfe bytes and give up at 100." },
    .{ .file = "284_fat_in_c.zig", .hint = "root_start is reserved + fat_copies * fat_sectors; data_start adds (root_entries * 32 + 511) / 512; cluster_sector(c) is data_start + (c - 2) * per_cluster. fat_next reads fat_start + c / 256 and get16 at (c % 256) * 2. fat_read_chain returns -2 if c < 2 or c >= 0xfff8 while done < size. fat_free_chain reads fat_next(c) before calling fat_set(c, 0)." },
};

/// How many of those are numbered exercises; the rest are checkpoints.
const numbered = count: {
    @setEvalBranchQuota(100_000);
    var n: usize = 0;
    for (exercises) |ex| {
        if (exerciseNumber(ex.file) != null) n += 1;
    }
    break :count n;
};

/// The highest exercise number. It's less than `numbered`, because some
/// exercises share a number: 190a and 190b are checked with -Dn=190.
const last_number = last: {
    @setEvalBranchQuota(100_000);
    var n: usize = 0;
    for (exercises) |ex| {
        if (exerciseNumber(ex.file)) |k| n = @max(n, k);
    }
    break :last n;
};

/// "017_reduce_axis.zig" is exercise 17, "190a_..." is exercise 190.
fn exerciseNumber(file: []const u8) ?usize {
    var end: usize = 0;
    while (end < file.len and std.ascii.isDigit(file[end])) end += 1;
    if (end == 0) return null;
    return std.fmt.parseInt(usize, file[0..end], 10) catch null;
}

/// "c2_checkpoint_part_two.zig" is checkpoint 2: the review of Part II.
fn checkpointNumber(file: []const u8) ?usize {
    if (file.len < 2 or file[0] != 'c') return null;
    var end: usize = 1;
    while (end < file.len and std.ascii.isDigit(file[end])) end += 1;
    if (end == 1) return null;
    return std.fmt.parseInt(usize, file[1..end], 10) catch null;
}

pub fn build(b: *std.Build) void {
    const check = b.allocator.create(Check) catch @panic("OOM");
    check.* = .{
        .step = .init(.{ .id = .custom, .name = "check exercises", .owner = b, .makeFn = make }),
        .only = b.option(usize, "n", "Check only exercise number n (-Dn=190 checks 190a and 190b)"),
        .checkpoint = b.option(usize, "checkpoint", "Check only checkpoint number n"),
        .chapter = b.option(usize, "chapter", "Check only chapter n, as numbered in README.md"),
        .part = b.option([]const u8, "part", "Check only part n (1 to 7, or I to VII), with its checkpoint"),
        .path = b.option([]const u8, "path", "Follow one of README.md's learning paths, by number or by a word of its goal: -Dpath=compiler"),
        .dir = dir: {
            const solutions = b.option(bool, "solutions", "Check the reference solutions") orelse false;
            const hard = b.option(bool, "hard", "Hard mode: the exercises in hard/, where you write whole functions") orelse false;
            break :dir if (solutions) "solutions" else if (hard) "hard" else "exercises";
        },
        .fresh = b.option(bool, "fresh", "Recheck exercises that passed before") orelse false,
        .watch = b.option(bool, "watch", "Stay running: check the exercise again every time you save it") orelse false,
        .list = b.option(bool, "list", "List the exercises and which ones pass, without checking anything") orelse false,
        .progress = b.option(bool, "progress", "Show progress by part and chapter, and what to do next") orelse false,
    };
    b.default_step.dependOn(&check.step);
}

const Check = struct {
    step: std.Build.Step,
    only: ?usize,
    checkpoint: ?usize,
    chapter: ?usize,
    part: ?[]const u8,
    path: ?[]const u8,
    dir: []const u8,
    fresh: bool,
    watch: bool,
    list: bool,
    progress: bool,
};

// ── The course's map, read from README.md ────────────────────────────────
//
// The chapter tables and the learning paths in README.md are the one place
// that says which exercises make up which chapter, part and path. -Dchapter,
// -Dpart, -Dpath, -Dlist and -Dprogress all read them from there, so a new
// chapter needs only its README row.

const Part = struct { number: usize, title: []const u8 };
const Chapter = struct { number: usize, title: []const u8, part: usize, first: usize, last: usize };
const LearningPath = struct { goal: []const u8, ranges: []const [2]usize };

const Course = struct {
    parts: []const Part = &.{},
    chapters: []const Chapter = &.{},
    paths: []const LearningPath = &.{},

    fn chapterOf(course: Course, number: usize) ?Chapter {
        for (course.chapters) |c| {
            if (c.first <= number and number <= c.last) return c;
        }
        return null;
    }

    /// The part an exercise belongs to: a checkpoint's number is its part's.
    fn partOf(course: Course, file: []const u8) ?usize {
        if (checkpointNumber(file)) |c| return c;
        const chapter = course.chapterOf(exerciseNumber(file).?) orelse return null;
        return chapter.part;
    }

    fn partTitle(course: Course, number: usize) []const u8 {
        for (course.parts) |p| {
            if (p.number == number) return p.title;
        }
        return "";
    }
};

fn readCourse(b: *std.Build) Course {
    const a = b.allocator;
    const text = b.build_root.handle.readFileAlloc(b.graph.io, "README.md", a, .limited(1 << 22)) catch return .{};
    var parts: std.ArrayList(Part) = .empty;
    var chapters: std.ArrayList(Chapter) = .empty;
    var paths: std.ArrayList(LearningPath) = .empty;
    var section: enum { other, part, paths } = .other;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r ");
        if (std.mem.startsWith(u8, line, "## ")) {
            section = .other;
            if (std.mem.startsWith(u8, line, "## Part ")) {
                // "## Part VII: from the transistor"
                const rest = line["## Part ".len..];
                const colon = std.mem.indexOfScalar(u8, rest, ':') orelse continue;
                const number = parseRoman(rest[0..colon]) orelse continue;
                parts.append(a, .{ .number = number, .title = std.mem.trim(u8, rest[colon + 1 ..], " ") }) catch @panic("OOM");
                section = .part;
            } else if (std.mem.eql(u8, line, "## Learning paths")) {
                section = .paths;
            }
            continue;
        }
        if (section == .other or !std.mem.startsWith(u8, line, "|")) continue;
        var cells = std.mem.splitScalar(u8, line[1..], '|');
        const first = std.mem.trim(u8, cells.next() orelse continue, " ");
        const second = std.mem.trim(u8, cells.next() orelse continue, " ");
        var ranges: std.ArrayList([2]usize) = .empty;
        var it: RangeIterator = .{ .text = second };
        while (it.next()) |r| ranges.append(a, r) catch @panic("OOM");
        if (ranges.items.len == 0) continue; // a header row, or a path with no exercises of its own
        switch (section) {
            .part => {
                // | 42. Cheating our way past the transistor | 209–210 | ... |
                const dot = std.mem.indexOf(u8, first, ". ") orelse continue;
                const number = std.fmt.parseInt(usize, first[0..dot], 10) catch continue;
                chapters.append(a, .{
                    .number = number,
                    .title = first[dot + 2 ..],
                    .part = parts.items[parts.items.len - 1].number,
                    .first = ranges.items[0][0],
                    .last = ranges.items[ranges.items.len - 1][1],
                }) catch @panic("OOM");
            },
            .paths => paths.append(a, .{ .goal = plainGoal(a, first), .ranges = ranges.items }) catch @panic("OOM"),
            .other => unreachable,
        }
    }
    return .{ .parts = parts.items, .chapters = chapters.items, .paths = paths.items };
}

fn parseRoman(s: []const u8) ?usize {
    if (s.len == 0) return null;
    var total: usize = 0;
    var prev: usize = 0;
    var i = s.len;
    while (i > 0) {
        i -= 1;
        const v: usize = switch (s[i]) {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            else => return null,
        };
        if (v < prev) total -= v else total += v;
        prev = @max(prev, v);
    }
    return total;
}

fn toRoman(buf: []u8, n: usize) []const u8 {
    const table = [_]struct { usize, []const u8 }{
        .{ 50, "L" }, .{ 40, "XL" }, .{ 10, "X" }, .{ 9, "IX" }, .{ 5, "V" }, .{ 4, "IV" }, .{ 1, "I" },
    };
    var len: usize = 0;
    var left = n;
    for (table) |t| {
        while (left >= t[0] and len + t[1].len <= buf.len) {
            @memcpy(buf[len..][0..t[1].len], t[1]);
            len += t[1].len;
            left -= t[0];
        }
    }
    return buf[0..len];
}

/// The exercise ranges in a README cell: "001–025, 040–053", "chapter 30
/// (156–160)", "001 to 245 in order", "209–210". Exercise numbers have
/// three digits, which keeps "chapters 1–4" and "10-411" out.
const RangeIterator = struct {
    text: []const u8,
    i: usize = 0,

    fn next(it: *RangeIterator) ?[2]usize {
        while (it.i < it.text.len) {
            const from = it.number() orelse {
                it.i += 1;
                continue;
            };
            for ([_][]const u8{ "–", "-", " to " }) |sep| {
                if (std.mem.startsWith(u8, it.text[it.i..], sep)) {
                    const save = it.i;
                    it.i += sep.len;
                    if (it.number()) |to| return .{ from, to };
                    it.i = save;
                }
            }
            return .{ from, from };
        }
        return null;
    }

    /// A three-digit number (with an optional letter: 190a) at it.i, not
    /// part of a longer word or number.
    fn number(it: *RangeIterator) ?usize {
        const s = it.text;
        const i = it.i;
        if (i + 3 > s.len) return null;
        if (i > 0 and (std.ascii.isAlphanumeric(s[i - 1]) or s[i - 1] == '-' or s[i - 1] == '.' or s[i - 1] == '/')) return null;
        for (s[i .. i + 3]) |ch| if (!std.ascii.isDigit(ch)) return null;
        var end = i + 3;
        if (end < s.len and std.ascii.isLower(s[end])) end += 1;
        if (end < s.len and std.ascii.isAlphanumeric(s[end])) return null;
        it.i = end;
        return std.fmt.parseInt(usize, s[i .. i + 3], 10) catch null;
    }
};

/// A learning path's goal as plain words: links become their text, and
/// remarks in parentheses go, so "build an ML compiler (George Hotz's
/// [Compilers for Machine Learning](...))" is "build an ML compiler".
fn plainGoal(a: std.mem.Allocator, cell: []const u8) []const u8 {
    var out: std.ArrayList(u8) = .empty;
    var depth: usize = 0;
    for (cell) |ch| {
        switch (ch) {
            '(' => depth += 1,
            ')' => depth -|= 1,
            '[', ']', '*', '`' => {},
            else => if (depth == 0) out.append(a, ch) catch @panic("OOM"),
        }
    }
    return std.mem.trim(u8, out.items, " ");
}

/// Whether every word of `query` starts a word of `goal`, ignoring case:
/// "compiler", "maths", "llm" and "kernel" each pick out one path.
fn goalMatches(goal: []const u8, query: []const u8) bool {
    var wanted = std.mem.tokenizeAny(u8, query, " ,-_");
    var any = false;
    while (wanted.next()) |w| {
        any = true;
        var words = std.mem.tokenizeAny(u8, goal, " ,.;:'\"-");
        const hit = while (words.next()) |word| {
            if (std.ascii.startsWithIgnoreCase(word, w)) break true;
        } else false;
        if (!hit) return false;
    }
    return any;
}

// ── Which exercises to check ─────────────────────────────────────────────

const Selection = struct {
    /// One entry per exercise in `exercises`.
    wanted: []bool,
    /// For messages: "chapter 3, Ops from primitives", "Part V", ...
    name: ?[]const u8,
    /// -Dn or -Dcheckpoint: always recheck, and say no more than the result.
    one: bool,
    count: usize,
};

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print(fmt ++ "\n", args);
    std.process.exit(2);
}

fn select(b: *std.Build, check: *const Check, course: Course) Selection {
    const a = b.allocator;
    if (check.only) |n| {
        if (n == 0 or n > last_number) fail("There is no exercise {d}. Pick 1 to {d}.", .{ n, last_number });
    }
    const checkpoints = exercises.len - numbered;
    if (check.checkpoint) |c| {
        if (c == 0 or c > checkpoints) fail("There is no checkpoint {d}. Pick 1 to {d}.", .{ c, checkpoints });
    }
    const no_map = "README.md has no chapter tables to read the course's map from.";
    var chapter: ?Chapter = null;
    if (check.chapter) |n| {
        if (course.chapters.len == 0) fail("{s}", .{no_map});
        for (course.chapters) |c| {
            if (c.number == n) chapter = c;
        }
        if (chapter == null) fail("There is no chapter {d}. Pick 1 to {d} (README.md's chapter tables).", .{ n, course.chapters[course.chapters.len - 1].number });
    }
    var part: ?usize = null;
    if (check.part) |s| {
        if (course.parts.len == 0) fail("{s}", .{no_map});
        part = std.fmt.parseInt(usize, s, 10) catch parseRoman(s) orelse fail("-Dpart wants a number, like -Dpart=5 or -Dpart=V.", .{});
        if (std.mem.eql(u8, course.partTitle(part.?), "")) {
            var buf: [8]u8 = undefined;
            fail("There is no Part {d}. Pick 1 to {d} (I to {s}).", .{ part.?, course.parts.len, toRoman(&buf, course.parts.len) });
        }
    }
    var path: ?LearningPath = null;
    if (check.path) |q| path = findPath(course, q);

    var wanted = a.alloc(bool, exercises.len) catch @panic("OOM");
    const filtered = check.chapter != null or check.part != null or check.path != null;
    // Numbered exercises first; then each checkpoint, which belongs to a
    // selection that holds every numbered exercise of its part.
    for (exercises, 0..) |ex, i| {
        const n = exerciseNumber(ex.file) orelse {
            wanted[i] = false;
            continue;
        };
        var ok = check.checkpoint == null;
        if (check.only) |want| ok = ok and n == want;
        if (chapter) |c| ok = ok and c.first <= n and n <= c.last;
        if (part) |p| ok = ok and course.partOf(ex.file) == p;
        if (path) |pa| ok = ok and for (pa.ranges) |r| {
            if (r[0] <= n and n <= r[1]) break true;
        } else false;
        wanted[i] = ok;
    }
    for (exercises, 0..) |ex, i| {
        const c = checkpointNumber(ex.file) orelse continue;
        var ok = check.only == null and (check.checkpoint == null or check.checkpoint.? == c);
        if (ok and filtered) {
            var members: usize = 0;
            for (exercises, 0..) |other, j| {
                if (exerciseNumber(other.file) == null or course.partOf(other.file) != c) continue;
                members += 1;
                if (!wanted[j]) ok = false;
            }
            if (members == 0) ok = false;
        }
        wanted[i] = ok;
    }

    var count: usize = 0;
    for (wanted) |w| count += @intFromBool(w);
    if (count == 0) {
        if (check.only) |n| fail("There is no exercise {d}{s}.", .{ n, if (filtered) " in that selection" else "" });
        fail("Those options together select no exercises.", .{});
    }

    var name: ?[]const u8 = null;
    if (chapter) |c| name = b.fmt("chapter {d} ({s})", .{ c.number, c.title });
    if (part) |p| {
        var buf: [8]u8 = undefined;
        name = b.fmt("Part {s} ({s})", .{ toRoman(&buf, p), course.partTitle(p) });
    }
    if (path) |pa| {
        for (course.paths, 1..) |other, k| {
            if (other.ranges.ptr == pa.ranges.ptr) name = b.fmt("path {d} ({s})", .{ k, pa.goal });
        }
    }
    if ((chapter != null and part != null) or (path != null and (chapter != null or part != null))) name = "that selection";
    return .{ .wanted = wanted, .name = name, .one = check.only != null or check.checkpoint != null, .count = count };
}

fn findPath(course: Course, query: []const u8) LearningPath {
    const p = std.debug.print;
    if (course.paths.len == 0) fail("README.md has no learning paths table.", .{});
    if (std.ascii.eqlIgnoreCase(query, "list")) {
        p("The learning paths in README.md:\n", .{});
        printPaths(course, null);
        p("Pick one by its number, or by a word of its goal that no other path has: -Dpath=compiler\n", .{});
        std.process.exit(0);
    }
    var match: ?LearningPath = null;
    var matches: usize = 0;
    if (std.fmt.parseInt(usize, query, 10)) |k| {
        if (k >= 1 and k <= course.paths.len) return course.paths[k - 1];
    } else |_| {
        for (course.paths) |pa| {
            if (goalMatches(pa.goal, query)) {
                match = pa;
                matches += 1;
            }
        }
        if (matches == 1) return match.?;
    }
    if (matches > 1) {
        p("More than one learning path matches \"{s}\":\n", .{query});
        printPaths(course, query);
    } else {
        p("No learning path matches \"{s}\". The paths in README.md:\n", .{query});
        printPaths(course, null);
    }
    fail("Pick one by its number, or by a word of its goal that no other path has: -Dpath=compiler", .{});
}

/// The paths, or only those matching `query`, with the exercises each takes.
fn printPaths(course: Course, query: ?[]const u8) void {
    const p = std.debug.print;
    for (course.paths, 1..) |pa, k| {
        if (query) |q| if (!goalMatches(pa.goal, q)) continue;
        p("  -Dpath={d}  {s}  (", .{ k, pa.goal });
        for (pa.ranges, 0..) |r, j| {
            if (j > 0) p(", ", .{});
            if (r[0] == r[1]) p("{d:0>3}", .{r[0]}) else p("{d:0>3}–{d:0>3}", .{ r[0], r[1] });
        }
        p(")\n", .{});
    }
}

// ── Remembered passes ────────────────────────────────────────────────────

/// A fingerprint of an exercise file (and the compiler), for remembering passes.
fn fingerprint(contents: []const u8) [16]u8 {
    var h = std.hash.Wyhash.init(0);
    h.update(@import("builtin").zig_version_string);
    h.update(contents);
    return std.fmt.hex(h.final());
}

/// Where passes are remembered: .zig-cache/zigrad/<dir>/<name>, one small
/// file per exercise, holding the fingerprint of the version that passed.
fn memoPath(b: *std.Build, dir: []const u8, ex: Exercise) []const u8 {
    return b.pathJoin(&.{ "zigrad", dir, ex.file[0 .. ex.file.len - ".zig".len] });
}

/// Whether this exercise, as it is now in `dir`, passed before.
fn passedBefore(b: *std.Build, dir: []const u8, ex: Exercise) bool {
    const io = b.graph.io;
    const contents = b.build_root.handle.readFileAlloc(io, b.pathJoin(&.{ dir, ex.file }), b.allocator, .limited(1 << 24)) catch return false;
    const old = b.cache_root.handle.readFileAlloc(io, memoPath(b, dir, ex), b.allocator, .limited(64)) catch return false;
    return std.mem.eql(u8, old, &fingerprint(contents));
}

// ── The build step ───────────────────────────────────────────────────────

fn make(step: *std.Build.Step, options: std.Build.Step.MakeOptions) !void {
    _ = options;
    const check: *Check = @fieldParentPtr("step", step);
    const b = step.owner;
    const course = readCourse(b);
    const selection = select(b, check, course);

    if (check.list) return list(b, check, course, selection);
    if (check.progress) return progress(b, check, course, selection);

    const io = b.graph.io;
    const tty = std.Io.File.stderr().isTty(io) catch false;
    while (true) {
        const failed = try runChecks(b, check, selection);
        if (failed == null and !(check.watch and selection.one)) {
            finished(check, course, selection);
            return;
        }
        if (!check.watch) std.process.exit(2);

        // Watch the exercise that failed, or with -Dn every file it checks
        // (still there after it passes, to try breaking it on purpose).
        var files: std.ArrayList([]const u8) = .empty;
        if (failed) |i| {
            try files.append(b.allocator, b.pathJoin(&.{ check.dir, exercises[i].file }));
        } else for (exercises, 0..) |ex, i| {
            if (selection.wanted[i]) try files.append(b.allocator, b.pathJoin(&.{ check.dir, ex.file }));
        }
        const before = try b.allocator.alloc(?Stamp, files.items.len);
        for (files.items, before) |f, *s| s.* = stamp(b, f);
        std.debug.print("\nWatching {s}{s}: save to check again (Ctrl-C stops).\n", .{
            files.items[0],
            if (files.items.len > 1) b.fmt(" and {d} more", .{files.items.len - 1}) else "",
        });
        waitForChange(b, files.items, before);
        if (tty) {
            std.debug.print("\x1b[2J\x1b[3J\x1b[H", .{}); // clear the screen and its scrollback
        } else {
            std.debug.print("\n──── {s} changed, checking again ────\n\n", .{files.items[0]});
        }
    }
}

/// Check the selected exercises in order. Returns the index of the first
/// one that fails, after printing its error and hint, or null if all pass.
fn runChecks(b: *std.Build, check: *const Check, selection: Selection) !?usize {
    const p = std.debug.print;
    const io = b.graph.io;

    // Put this zig first on PATH, so exercises that run `zig cc` (052)
    // use the same compiler as the build.
    var env = try b.graph.environ_map.clone(b.allocator);
    const zig_dir = std.fs.path.dirname(b.graph.zig_exe) orelse ".";
    const old_path = env.get("PATH") orelse "";
    const sep = if (@import("builtin").os.tag == .windows) ";" else ":";
    try env.put("PATH", b.fmt("{s}{s}{s}", .{ zig_dir, sep, old_path }));

    b.cache_root.handle.createDirPath(io, b.pathJoin(&.{ "zigrad", check.dir })) catch {};

    // Remembered passes are summarized in one line instead of one each.
    var skipped: usize = 0;
    var first_skipped: []const u8 = "";
    var last_skipped: []const u8 = "";
    var done: usize = 0;

    for (exercises, 0..) |ex, index| {
        if (!selection.wanted[index]) continue;
        defer done += 1;
        const rel = b.pathJoin(&.{ check.dir, ex.file });
        const name = ex.file[0 .. ex.file.len - ".zig".len];

        const memo = memoPath(b, check.dir, ex);
        const contents = b.build_root.handle.readFileAlloc(io, rel, b.allocator, .limited(1 << 24)) catch "";
        const print = fingerprint(contents);
        if (!check.fresh and !selection.one) {
            const old = b.cache_root.handle.readFileAlloc(io, memo, b.allocator, .limited(64)) catch "";
            if (std.mem.eql(u8, old, &print)) {
                if (skipped == 0) first_skipped = name;
                last_skipped = name;
                skipped += 1;
                continue;
            }
        }
        if (skipped > 0) {
            printSkipped(skipped, first_skipped, last_skipped);
            skipped = 0;
        }

        // A few exercises need extra flags for `zig test` (the GPU ones link
        // libc, to load the driver). They say so in a line of the file:
        // `// zig test flags: -lc`.
        var argv: std.ArrayList([]const u8) = .empty;
        try argv.appendSlice(b.allocator, &.{ b.graph.zig_exe, "test" });
        const marker = "\n// zig test flags: ";
        if (std.mem.indexOf(u8, contents, marker)) |at| {
            const start = at + marker.len;
            const end = std.mem.indexOfScalarPos(u8, contents, start, '\n') orelse contents.len;
            var flags = std.mem.tokenizeScalar(u8, contents[start..end], ' ');
            while (flags.next()) |flag| try argv.append(b.allocator, flag);
        }
        try argv.append(b.allocator, b.pathFromRoot(rel));

        const result = try std.process.run(b.allocator, b.graph.io, .{
            .argv = argv.items,
            .cwd = .{ .path = b.pathFromRoot(".") },
            .environ_map = &env,
        });
        const passed = switch (result.term) {
            .exited => |code| code == 0,
            else => false,
        };

        if (passed) {
            // Tests skip themselves when what they need is missing (a
            // GPU, the Verilog simulator). Then nothing checked that part
            // of the answer: say so, and don't remember it as a pass, so
            // that it is tried again once the tool is there.
            if (testsSkipped(result.stderr)) {
                p("  ✓ {s}  (some tests skipped: `zig test {s}` says which)\n", .{ name, rel });
            } else {
                p("  ✓ {s}\n", .{name});
                b.cache_root.handle.writeFile(io, .{ .sub_path = memo, .data = &print }) catch {};
            }
            continue;
        }

        p("  ✗ {s}\n\n{s}\n", .{ name, result.stderr });
        if (!selection.one) {
            p("Progress{s}{s}: [", .{ if (selection.name != null) " in " else "", selection.name orelse "" });
            bar(done, selection.count, 40);
            p("] {d}/{d}\n", .{ done, selection.count });
        }
        p("Hint: {s}\n\n", .{ex.hint});
        if (check.watch) {
            p("Edit {s}: it is checked again each time you save it.\n", .{rel});
        } else {
            p("Edit {s} and run the same `zig build` again (add -Dwatch to recheck on every save).\n", .{rel});
        }
        if (std.mem.eql(u8, check.dir, "hard")) p("Too much for now? The fill-in version is exercises/{s}\n", .{ex.file});
        p("Really stuck? The answer is in solutions/{s}\n", .{ex.file});
        return index;
    }

    if (skipped > 0) printSkipped(skipped, first_skipped, last_skipped);
    return null;
}

/// What to say when everything selected passes.
fn finished(check: *const Check, course: Course, selection: Selection) void {
    const p = std.debug.print;
    if (selection.one) return;
    const hard = std.mem.eql(u8, check.dir, "hard");
    if (selection.name) |name| {
        p("\nAll {d} exercises of {s} pass{s}.\n", .{ selection.count, name, if (hard) " in hard mode" else "" });
        const just_a_chapter = check.part == null and check.path == null;
        if (check.chapter != null and just_a_chapter) {
            const n = check.chapter.?;
            if (!hard) p("Come back to it in a day or two in hard mode: zig build -Dhard -Dchapter={d}\n", .{n});
            for (course.chapters) |c| {
                if (c.number == n + 1) p("Next: chapter {d}, {s}: zig build{s} -Dchapter={d}\n", .{ c.number, c.title, if (hard) " -Dhard" else "", c.number });
            }
        }
        p("Where you are overall: zig build -Dprogress\n", .{});
        return;
    }
    p(
        \\
        \\All {d} exercises and checkpoints pass. From flat memory to transformers, from the
        \\chain rule to tensor cores and warp shuffles, from UIR through rangeify
        \\to kernels running on your own GPU: you've built every major piece of
        \\tinygrad and the maths underneath it. And then the machine under that:
        \\gates, a processor, a compiler, an operating system, a network stack and
        \\a browser, from the transistor up.
        \\
        \\Next: read tinygrad's own source (github.com/tinygrad/tinygrad), and build
        \\your own compiler: project/README.md. You'll recognize all of it.
        \\
    , .{exercises.len});
}

/// Whether `zig test` reported skipped tests: its last line is then
/// "N passed; M skipped; 0 failed."
fn testsSkipped(stderr: []const u8) bool {
    const at = std.mem.indexOf(u8, stderr, " passed; ") orelse return false;
    const rest = stderr[at + " passed; ".len ..];
    return std.mem.indexOf(u8, rest[0..@min(rest.len, 16)], " skipped") != null and rest[0] != '0';
}

fn printSkipped(count: usize, first: []const u8, last: []const u8) void {
    if (count == 1) {
        std.debug.print("  ✓ {s}\n", .{first});
    } else {
        std.debug.print("  ✓ {s} ... {s} ({d} passed before)\n", .{ first, last, count });
    }
}

fn bar(done: usize, total: usize, width: usize) void {
    const filled = if (total == 0) 0 else done * width / total;
    for (0..width) |i| std.debug.print("{s}", .{if (i < filled) "█" else "░"});
}

// ── -Dwatch ──────────────────────────────────────────────────────────────

const Stamp = struct { mtime: i96, size: u64 };

fn stamp(b: *std.Build, path: []const u8) ?Stamp {
    const st = b.build_root.handle.statFile(b.graph.io, path, .{}) catch return null;
    return .{ .mtime = st.mtime.nanoseconds, .size = st.size };
}

/// Sleep until one of the files changes. Polling a few stat() calls a
/// second costs nothing, and works the same on Linux, macOS and Windows.
/// A file that is missing for a moment (editors that save by renaming)
/// is waited for, not reported as a change.
fn waitForChange(b: *std.Build, files: []const []const u8, before: []const ?Stamp) void {
    const io = b.graph.io;
    while (true) {
        io.sleep(.fromMilliseconds(300), .awake) catch {};
        for (files, before) |f, old| {
            const now = stamp(b, f) orelse continue;
            if (old == null or now.mtime != old.?.mtime or now.size != old.?.size) {
                // let the editor finish writing
                io.sleep(.fromMilliseconds(100), .awake) catch {};
                return;
            }
        }
    }
}

// ── -Dlist and -Dprogress ────────────────────────────────────────────────

const Status = struct { fill_in: []bool, hard: []bool };

fn statuses(b: *std.Build) Status {
    const s: Status = .{
        .fill_in = b.allocator.alloc(bool, exercises.len) catch @panic("OOM"),
        .hard = b.allocator.alloc(bool, exercises.len) catch @panic("OOM"),
    };
    for (exercises, 0..) |ex, i| {
        s.fill_in[i] = passedBefore(b, "exercises", ex);
        s.hard[i] = passedBefore(b, "hard", ex);
    }
    return s;
}

/// The first selected exercise not yet passed, in hard/ with -Dhard.
fn nextUp(check: *const Check, selection: Selection, status: Status) ?usize {
    const done = if (std.mem.eql(u8, check.dir, "hard")) status.hard else status.fill_in;
    for (exercises, 0..) |_, i| {
        if (selection.wanted[i] and !done[i]) return i;
    }
    return null;
}

fn list(b: *std.Build, check: *const Check, course: Course, selection: Selection) void {
    const p = std.debug.print;
    const status = statuses(b);
    const next = nextUp(check, selection, status);
    var part: ?usize = 0;
    var chapter: ?usize = 0;
    var counts = [2]usize{ 0, 0 };
    p("First column: filled in (exercises/). Second: hard mode (hard/).\n✓ passed   · not yet   → next\n", .{});
    for (exercises, 0..) |ex, i| {
        if (!selection.wanted[i]) continue;
        const this_part = course.partOf(ex.file);
        if (this_part != part) {
            part = this_part;
            chapter = 0;
            var buf: [8]u8 = undefined;
            if (this_part) |n| p("\nPart {s}: {s}\n", .{ toRoman(&buf, n), course.partTitle(n) }) else p("\nNot in README.md's chapter tables\n", .{});
        }
        if (exerciseNumber(ex.file)) |n| {
            const c = course.chapterOf(n);
            const this_chapter: ?usize = if (c) |cc| cc.number else null;
            if (this_chapter != chapter) {
                chapter = this_chapter;
                if (c) |cc| p("  {d}. {s}\n", .{ cc.number, cc.title });
            }
        } else if (chapter != null) {
            chapter = null;
            p("  Checkpoint\n", .{});
        }
        counts[0] += @intFromBool(status.fill_in[i]);
        counts[1] += @intFromBool(status.hard[i]);
        p("   {s} {s}  {s} {s}\n", .{
            if (status.fill_in[i]) "✓" else "·",
            if (status.hard[i]) "✓" else "·",
            if (next == i) "→" else " ",
            ex.file[0 .. ex.file.len - ".zig".len],
        });
    }
    p("\n{d} of {d} pass filled in, {d} in hard mode.\n", .{ counts[0], selection.count, counts[1] });
    printNext(check, course, selection, status);
}

fn printNext(check: *const Check, course: Course, selection: Selection, status: Status) void {
    const p = std.debug.print;
    const hard = std.mem.eql(u8, check.dir, "hard");
    if (nextUp(check, selection, status)) |i| {
        const ex = exercises[i];
        const name = ex.file[0 .. ex.file.len - ".zig".len];
        const flag = if (hard) " -Dhard" else "";
        if (exerciseNumber(ex.file)) |n| {
            if (course.chapterOf(n)) |c| {
                p("Next{s}: {s}, in chapter {d} ({s}): zig build{s} -Dn={d}\n", .{ if (hard) " in hard mode" else "", name, c.number, c.title, flag, n });
            } else p("Next: {s}: zig build{s} -Dn={d}\n", .{ name, flag, n });
        } else p("Next: {s}: zig build{s} -Dcheckpoint={d}\n", .{ name, flag, checkpointNumber(ex.file).? });
    } else {
        p("Everything here passes{s}.\n", .{if (hard) " in hard mode" else ""});
    }
    if (hard) return;
    // Spacing: the earliest chapter that is filled in but not yet done in
    // hard mode is the one to redo from memory now.
    for (course.chapters) |c| {
        var members: usize = 0;
        var filled: usize = 0;
        var hard_done: usize = 0;
        for (exercises, 0..) |ex, i| {
            const n = exerciseNumber(ex.file) orelse continue;
            if (!selection.wanted[i] or n < c.first or n > c.last) continue;
            members += 1;
            filled += @intFromBool(status.fill_in[i]);
            hard_done += @intFromBool(status.hard[i]);
        }
        if (members > 0 and filled == members and hard_done < members) {
            p("To make it stick: chapter {d} ({s}) is filled in, {d}/{d} done in hard mode: zig build -Dhard -Dchapter={d}\n", .{ c.number, c.title, hard_done, members, c.number });
            return;
        }
    }
}

fn progress(b: *std.Build, check: *const Check, course: Course, selection: Selection) void {
    const p = std.debug.print;
    const status = statuses(b);
    const title_width = 38;
    const bar_width = 12;
    p("{s: <38}  {s: <20}  {s}\n", .{ "", "fill in (exercises/)", "hard (hard/)" });

    const Row = struct {
        fn print(title: []const u8, s: Status, sel: Selection, comptime member: anytype, ctx: anytype) void {
            var total: usize = 0;
            var done = [2]usize{ 0, 0 };
            for (exercises, 0..) |ex, i| {
                if (!sel.wanted[i] or !member(ctx, ex)) continue;
                total += 1;
                done[0] += @intFromBool(s.fill_in[i]);
                done[1] += @intFromBool(s.hard[i]);
            }
            if (total == 0) return;
            pad(title, title_width);
            for (done, 0..) |d, k| {
                std.debug.print("  ", .{});
                bar(d, total, bar_width);
                std.debug.print(" {d: >3}/{d}", .{ d, total });
                if (k == 0) for (0..3 -| digits(total)) |_| std.debug.print(" ", .{});
            }
            std.debug.print("\n", .{});
        }
    };
    const inPart = struct {
        fn f(ctx: struct { Course, usize }, ex: Exercise) bool {
            return ctx[0].partOf(ex.file) == ctx[1];
        }
    }.f;
    const inChapter = struct {
        fn f(c: Chapter, ex: Exercise) bool {
            const n = exerciseNumber(ex.file) orelse return false;
            return c.first <= n and n <= c.last;
        }
    }.f;
    const isCheckpoint = struct {
        fn f(c: usize, ex: Exercise) bool {
            return checkpointNumber(ex.file) == c;
        }
    }.f;
    const unmapped = struct {
        fn f(course_: Course, ex: Exercise) bool {
            return course_.partOf(ex.file) == null;
        }
    }.f;
    const everything = struct {
        fn f(_: void, _: Exercise) bool {
            return true;
        }
    }.f;

    for (course.parts) |part| {
        var buf: [8]u8 = undefined;
        Row.print(b.fmt("Part {s}: {s}", .{ toRoman(&buf, part.number), part.title }), status, selection, inPart, .{ course, part.number });
        for (course.chapters) |c| {
            if (c.part == part.number) Row.print(b.fmt("  {d: >2}. {s}", .{ c.number, c.title }), status, selection, inChapter, c);
        }
        Row.print(b.fmt("      checkpoint {d}", .{part.number}), status, selection, isCheckpoint, part.number);
    }
    Row.print("Not in README.md's chapter tables", status, selection, unmapped, course);
    p("\n", .{});
    Row.print(if (selection.name != null) "Total" else "The whole course", status, selection, everything, {});
    p("\n", .{});
    printNext(check, course, selection, status);
}

fn digits(n: usize) usize {
    return if (n < 10) 1 else 1 + digits(n / 10);
}

/// Print `s` cut or padded to `width` columns (counting UTF-8 characters).
fn pad(s: []const u8, width: usize) void {
    var cols: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        if (cols == width - 1 and i + len < s.len) {
            std.debug.print("…", .{});
            cols += 1;
            break;
        }
        std.debug.print("{s}", .{s[i..@min(s.len, i + len)]});
        i += len;
        cols += 1;
    }
    while (cols < width) : (cols += 1) std.debug.print(" ", .{});
}
