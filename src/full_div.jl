# Division by a normal number
#
# `div.full` computes `a / b` as `a * rcp(b)`, which takes 2 instructions. But the hardware's
# reciprocal flushes subnormal numbers, so `ptxas` first scales both operands if `b` is subnormal
# or larger than 2^126. That takes 6 more instructions, which run for every `b`: two comparisons
# and up to four products. Here, the divisions of a block are done without scaling, and one check
# finds out whether any of them needed it. If so, a separate block repeats them with `div.full`,
# together with what was computed from their results. The result has the same bits.

# Divisions of a block that one check can cover, and the instructions between them that use a
# quotient. Those run before the check, so with a wrong quotient if it fails.
struct DivisionSegment
    divisions::Vector{LLVM.Instruction}
    repeated::Vector{LLVM.Instruction}          # the divisions and what depends on them, in order
end

"""
    skip_division_scaling!(f::LLVM.Function)

Replace the divisions of a block by products with `rcp.approx.ftz`, followed by one check that no
divisor is subnormal, or finite and above 2^126. Return the number of divisions replaced. These are
calls of `llvm.nvvm.div.full`, and `fdiv` instructions, which the back-end must lower to the same.
"""
function skip_division_scaling!(f::LLVM.Function)
    # `div.full.ftz` has a cheaper scaling, with other results
    flushes_subnormals(f) && return 0
    segments = reduce(vcat, [division_segments(bb) for bb in f.blocks])
    @dispose builder=IRBuilder() begin
        foreach(segment -> emit_segment!(builder, segment), segments)
    end
    return sum(segment -> length(segment.divisions), segments; init=0)
end

is_full_division(inst::LLVM.Instruction) = is_exact_division(inst) ||
    inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function &&
    inst.called_operand.name == "llvm.nvvm.div.full"

# can the instruction run with any operands, and run twice? A wrong index could make a load fail.
can_repeat(inst::LLVM.Instruction) =
    !(inst isa LLVM.PHIInst) && !LLVM.may_read_from_memory(inst) &&
    !LLVM.may_have_side_effects(inst) && LLVM.is_safe_to_speculatively_execute(inst)

function division_segments(bb::LLVM.BasicBlock)
    segments = [DivisionSegment([], [])]
    uses = Set{LLVM.Value}()
    pending = LLVM.Instruction[]            # uses after the last division
    for inst in bb.instructions
        inst == LLVM.terminator(bb) && break
        segment = last(segments)
        if is_full_division(inst)
            append!(segment.repeated, pending); empty!(pending)
            push!(segment.divisions, inst); push!(segment.repeated, inst)
            push!(uses, inst)
        elseif any(in(uses), inst.operands)
            if can_repeat(inst)
                push!(pending, inst); push!(uses, inst)
            else
                push!(segments, DivisionSegment([], []))
                empty!(uses); empty!(pending)
            end
        end
    end
    # for a single division, the check costs as much as the scaling
    return filter!(segment -> length(segment.divisions) > 1, segments)
end

function emit_segment!(builder::IRBuilder, segment::DivisionSegment)
    mod = module_of(first(segment.divisions))
    rcp = _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.f", rcp_type())
    # a product that is not fused into a sum, as the result of `div.full` would not be either
    product_type = LLVM.FunctionType(LLVM.FloatType(), fill(LLVM.FloatType(), 2))
    product = _declare_pure_intrinsic!(mod, "llvm.nvvm.mul.rn.f", product_type)

    # first the copies, which use each other instead of the originals
    copies = Dict{LLVM.Value,LLVM.Instruction}()
    for inst in segment.repeated
        copies[inst] = copy(inst)
        for op in unique(inst.operands)
            haskey(copies, op) && replace_uses!(copies[inst], op, copies[op])
        end
    end

    quotients = Dict{LLVM.Value,LLVM.Value}()
    reciprocals = Dict{LLVM.Value,LLVM.Value}()
    checks = LLVM.Value[]
    for inst in segment.divisions
        a, b = inst.operands[1], inst.operands[2]       # with the quotients replaced already
        position!(builder, LLVM.before(inst))
        if !haskey(reciprocals, b)
            r = reciprocals[b] = call!(builder, rcp_type(), rcp, LLVM.Value[b])
            # The error of the reciprocal, `b * r - 1`, is infinite for a subnormal `b`, and -1 if
            # `r` was flushed. For zeros, infinities and NaN it is NaN, and scaling has no effect.
            err = fma!(builder, mod, b, r, f32(-1))
            wrong = fcmp!(builder, RP.OGT, fabs!(builder, mod, err), f32(0.5))
            push!(checks, isempty(checks) ? wrong : or!(builder, last(checks), wrong))
        end
        is_one = a isa LLVM.ConstantFP && convert(Float32, a) == 1
        q = quotients[inst] = is_one ? reciprocals[b] :
                              call!(builder, product_type, product, LLVM.Value[a, reciprocals[b]])
        foreach(user -> replace_uses!(user, inst, q), segment.repeated)
    end

    final = last(segment.divisions)
    head = LLVM.parent(final)
    rest = first(Iterators.drop(Iterators.dropwhile(!=(final), head.instructions), 1))
    slow = LLVM.split_block_and_insert_if_then!(last(checks), rest; weights=(1, 2000))
    foreach(inst -> move!(copies[inst], LLVM.before(slow)), segment.repeated)
    position!(builder, LLVM.before(rest))
    for inst in segment.repeated
        # what comes later, which includes the phis of a loop that starts with this block
        later = filter(unique(inst.users)) do user
            user isa LLVM.PHIInst || LLVM.parent(user) != head
        end
        isempty(later) && continue
        result = phi!(builder, inst.value_type)
        append!(result.incoming, [(get(quotients, inst, inst), head), (copies[inst], LLVM.parent(slow))])
        foreach(user -> replace_uses!(user, inst, result), later)
    end
    foreach(erase!, segment.divisions)
    return
end

skips_division_scaling(target::PTXCompilerTarget) =
    is_enabled(target, "F54") && is_enabled(target, "F54div") &&
    target.prec_div == 1 && !target.fastmath && !target.ftz

function skip_division_scaling!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module)
    skips_division_scaling(job.config.target) || return
    for f in mod.functions
        isdeclaration(f) || skip_division_scaling!(f)
    end
    return
end
