# Division by a normal number
#
# `div.full` computes `a / b` as `a * rcp(b)`, which takes 2 instructions. But the hardware's
# reciprocal flushes subnormal numbers, so `ptxas` first scales both operands if `b` is subnormal
# or larger than 2^126. That takes 6 more instructions, which run for every `b`: two comparisons
# and up to four products. Here, a region of the function divides without scaling, and one check at
# its end finds out whether any divisor needed it. If so, a copy of the region, with the original
# divisions, runs too. The result has the same bits.
#
# A region has one entry and no loops, and does nothing that can't be done twice, or with a wrong
# quotient, such as storing a value, or loading one from an address that depends on a quotient.
#
# The last product of `div.full` can be fused into sums (see `fused_products.jl`). So no block is split
# between a product or a quotient and such a sum, and `ptxas` may fuse the products that replace divisions.

is_full_division(inst::LLVM.Instruction) = is_exact_division(inst) ||
    inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function &&
    inst.called_operand.name == "llvm.nvvm.div.full"

is_reciprocal(inst::LLVM.Instruction) =
    inst.operands[1] isa LLVM.ConstantFP && convert(Float32, inst.operands[1]) == 1

# Is it `1 / b` in a sum with a product? If both operands can be fused, `ptxas` fuses the first one.
# But `rcp(b)` is no product, so the other operand would be fused in its place.
function precedes_product(inst::LLVM.Instruction)
    is_reciprocal(inst) && used_by_sums_only(inst) || return false
    return any(sums_of(inst)) do sum
        first, second = without_negation.(sum.operands)
        first == inst && (second isa LLVM.FMulInst ||
                          second isa LLVM.Instruction && is_full_division(second)) &&
            LLVM.parent(second) == LLVM.parent(sum) && used_by_sums_only(second)
    end
end

# the divisions to replace. `ptxas` divides by a constant with one product anyway.
is_replaceable(inst::LLVM.Instruction) = is_full_division(inst) &&
    !(inst.operands[2] isa LLVM.ConstantFP) && !precedes_product(inst)

is_call_to(inst::LLVM.Instruction, name::String) = inst isa LLVM.CallInst &&
    inst.called_operand isa LLVM.Function && inst.called_operand.name == name

# does the function, or the thread, end here?
is_final(inst::LLVM.Instruction) = inst isa LLVM.TerminatorInst && isempty(LLVM.successors(inst))

# can the instruction run twice?
function is_repeatable(inst::LLVM.Instruction)
    (inst isa LLVM.AllocaInst || is_final(inst)) && return false
    if inst isa LLVM.CallInst
        is_call_to(inst, "llvm.assume") && return true
        haskey(inst.function_attributes, "convergent") && return false
        f = inst.called_operand
        f isa LLVM.Function && haskey(f.function_attributes, "convergent") && return false
    end
    return !LLVM.may_write_to_memory(inst)
end

# can the instruction run if it should not, and with wrong operands if it `depends` on a quotient?
function is_harmless(inst::LLVM.Instruction, depends::Bool)
    (inst isa LLVM.PHIInst || inst isa LLVM.TerminatorInst) && return true
    if inst isa LLVM.CallInst
        is_call_to(inst, "llvm.assume") && return true
        # assembly can load a value without saying so
        inst.called_operand isa LLVM.Function || return all(is_f32, inst.arguments)
        return !LLVM.may_read_from_memory(inst)
    end
    # parameters can always be read, but not from a wrong address
    inst isa LLVM.LoadInst && inst.operands[1].value_type.addrspace == 101 && return !depends
    return LLVM.is_safe_to_speculatively_execute(inst)
end

# What belongs to a region of a block: from `first` up to `last`. Either that is the terminator and
# belongs to it too, or the region `ends` before it.
struct RegionPart
    first::LLVM.Instruction
    last::LLVM.Instruction
    ends::Bool
end
block(part::RegionPart) = LLVM.parent(part.first)
# all instructions of a block from this one on
instructions_from(inst::LLVM.Instruction) = Iterators.dropwhile(!=(inst), LLVM.parent(inst).instructions)

function divisions(part::RegionPart)
    insts = Iterators.takewhile(!=(part.last), instructions_from(part.first))
    return LLVM.Instruction[inst for inst in insts if is_replaceable(inst)]
end
divisions(region::Vector{RegionPart}) = reduce(vcat, divisions.(region))

# Divide the function into regions, each of them as large as possible.
function division_regions(f::LLVM.Function, postdomtree::LLVM.PostDomTree)
    regions = Vector{RegionPart}[]
    order = blocks_in_reverse_postorder(f)
    # where the next region of a block begins, or nothing if all of it belongs to one
    rest = Dict{LLVM.BasicBlock,Union{Nothing,LLVM.Instruction}}(
        bb => first(Iterators.dropwhile(inst -> inst isa LLVM.PHIInst, bb.instructions)) for bb in order)
    for (i, bb) in enumerate(order)
        while rest[bb] !== nothing
            push!(regions, grow_region!(rest, view(order, i:length(order)), postdomtree))
        end
    end
    return regions
end

function grow_region!(rest, order, postdomtree)
    region = RegionPart[]
    inside = Set{LLVM.BasicBlock}()         # blocks that belong to the region with their terminator
    uncertain = Set{LLVM.Value}()           # values that depend on a quotient
    branches = LLVM.Instruction[]           # that depend on one
    for bb in order
        start = rest[bb]
        if !isempty(region)
            all(in(inside), LLVM.predecessors(bb)) || continue
            start = first(bb.instructions)
        end
        may_not_run = any(branch -> !LLVM.dominates(postdomtree, first(bb.instructions), branch), branches)
        last = LLVM.terminator(bb)
        for inst in instructions_from(start)
            depends = any(in(uncertain), inst.operands)
            if !is_repeatable(inst) || (depends || may_not_run) && !is_harmless(inst, depends)
                last = inst
                break
            end
            if depends || is_replaceable(inst) || inst isa LLVM.PHIInst && !isempty(branches)
                push!(uncertain, inst)
            end
        end
        ends = !(last isa LLVM.TerminatorInst) || is_final(last)
        ends && last == start && !isempty(region) && continue       # nothing of this block belongs to it
        push!(region, RegionPart(start, last, ends))
        if ends
            rest[bb] = is_final(last) ? nothing : first(Iterators.drop(instructions_from(last), 1))
        else
            rest[bb] = nothing
            push!(inside, bb)
            last in uncertain && push!(branches, last)
        end
    end
    return region
end

# The instructions of a block, and whether it can be split before each of them.
function split_points(bb::LLVM.BasicBlock)
    insts = collect(bb.instructions)
    position = Dict(inst => i for (i, inst) in enumerate(insts))
    allowed = trues(length(insts))
    for (i, inst) in enumerate(insts)
        inst isa LLVM.FMulInst || is_full_division(inst) || continue
        for sum in sums_of(inst)
            allowed[i+1:get(position, sum, i)] .= false
        end
    end
    return insts, position, allowed
end

# Leave out what comes before the first division and after the last one, as far as possible.
function trim(region::Vector{RegionPart})
    trimmed = RegionPart[]
    kept = Set{LLVM.BasicBlock}()
    for part in reverse(region)
        last = part.last
        if part.ends || !any(in(kept), LLVM.successors(last))
            own = divisions(part)
            isempty(own) && continue
            insts, position, allowed = split_points(block(part))
            i = findnext(allowed, position[own[end]] + 1)
            (i === nothing || i > position[last]) && continue
            part = RegionPart(part.first, insts[i], true)
        end
        pushfirst!(trimmed, part)
        push!(kept, block(part))
    end
    while !isempty(trimmed)
        head = popfirst!(trimmed)
        own = divisions(head)
        if isempty(own) && count(in(kept), unique(LLVM.successors(head.last))) == 1
            # the next part is the only one that follows: enter there, after its phi nodes
            next = popfirst!(trimmed)
            start = first(Iterators.dropwhile(inst -> inst isa LLVM.PHIInst, instructions_from(next.first)))
            pushfirst!(trimmed, RegionPart(start, next.last, next.ends))
            continue
        end
        insts, position, allowed = split_points(block(head))
        target = isempty(own) ? position[head.last] : position[own[1]]
        i = findprev(allowed, target)
        if i === nothing || i < position[head.first]
            i = findnext(allowed, target)
            i < position[head.last] || return RegionPart[]
        end
        return pushfirst!(trimmed, RegionPart(insts[i], head.last, head.ends))
    end
    return trimmed
end

"""
    skip_division_scaling!(f::LLVM.Function)

Replace divisions by products with `rcp.approx.ftz`, followed by one check for each region that no
divisor is subnormal, or finite and above 2^126. Return the number of divisions replaced. These are
calls of `llvm.nvvm.div.full`, and `fdiv` instructions, which the back-end must lower to the same.
"""
function skip_division_scaling!(f::LLVM.Function)
    # `div.full.ftz` has a cheaper scaling, with other results
    flushes_subnormals(f) && return 0
    any(is_replaceable(inst) for bb in f.blocks for inst in bb.instructions) || return 0
    regions = trim.(LLVM.PostDomTree(postdomtree -> division_regions(f, postdomtree), f))
    # for a single division, the check costs as much as the scaling
    filter!(region -> !isempty(region) && length(divisions(region)) > 1, regions)
    @dispose builder=IRBuilder() begin
        counts = [divide_without_scaling!(builder, f, region) for region in regions]
        isempty(regions) || run!(PromotePass(), f)
        return sum(counts; init=0)
    end
end

# insert a block between `from` and its successor `to`, for all edges between them
function split_edge!(builder::IRBuilder, from::LLVM.BasicBlock, to::LLVM.BasicBlock)
    bb = BasicBlock(LLVM.parent(from), "division.exit")
    move!(bb, LLVM.after(from))
    position!(builder, LLVM.at_end(bb))
    br!(builder, to)
    targets = LLVM.successors(LLVM.terminator(from))
    foreach(i -> targets[i] == to && (targets[i] = bb), eachindex(targets))
    for phi in collect(Iterators.takewhile(inst -> inst isa LLVM.PHIInst, to.instructions))
        incoming = unique([value => (pred == from ? bb : pred) for (value, pred) in phi.incoming])
        position!(builder, LLVM.before(phi))
        new = phi!(builder, phi.value_type)
        append!(new.incoming, [(value, pred) for (value, pred) in incoming])
        replace_uses!(phi, new)
        erase!(phi)
    end
    return bb
end

function divide_without_scaling!(builder::IRBuilder, f::LLVM.Function, region::Vector{RegionPart})
    mod = LLVM.parent(f)
    replaced = divisions(region)

    # give the region blocks of its own, and find where it is left: `exits` has its last blocks,
    # with the block that follows each of them and nothing else
    head = first(region)
    exits = Pair{LLVM.BasicBlock,LLVM.BasicBlock}[]
    ends = [part.ends ? LLVM.split_block!(part.last) : nothing for part in region]
    entry = LLVM.split_block!(head.first)
    blocks = block.(region)
    for (bb, rest) in zip(blocks, ends)
        if rest !== nothing
            push!(exits, bb => rest)
        else
            for succ in unique(collect(LLVM.successors(bb)))
                succ in blocks && succ != entry || push!(exits, bb => split_edge!(builder, bb, succ))
            end
        end
    end

    # copy it
    copies = Dict{LLVM.Value,LLVM.Value}(bb => BasicBlock(f, "division.scaled") for bb in blocks)
    for bb in blocks
        position!(builder, LLVM.at_end(copies[bb]))
        for inst in bb.instructions
            new = inst isa LLVM.PHIInst ? phi!(builder, inst.value_type) : move!(copy(inst), LLVM.at_end(copies[bb]))
            copies[inst] = new
        end
    end
    for bb in blocks, inst in bb.instructions
        new = copies[inst]
        if inst isa LLVM.PHIInst
            append!(new.incoming, [(get(copies, value, value), copies[pred]) for (value, pred) in inst.incoming])
        else
            for (i, op) in enumerate(inst.operands)
                haskey(copies, op) && (new.operands[i] = copies[op])
            end
        end
    end

    # divide without scaling in the original
    position!(builder, LLVM.before(first(first(f.blocks).instructions)))
    bool = LLVM.Int1Type()
    needs_scaling = alloca!(builder, bool, "needs_scaling")
    position!(builder, LLVM.before(first(entry.instructions)))
    store!(builder, ConstantInt(bool, 0), needs_scaling)
    rcp = _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.f", rcp_type())
    # LLVM would also fuse a product if other instructions use it
    product_type = LLVM.FunctionType(LLVM.FloatType(), fill(LLVM.FloatType(), 2))
    product = LLVM.InlineAsm(product_type, "mul.f32 \$0, \$1, \$2;", "=f,f,f", false)
    reciprocals = Dict{LLVM.Value,Vector{LLVM.Instruction}}()
    domtree = LLVM.DomTree(f)
    for inst in replaced
        a, b = inst.operands[1], inst.operands[2]
        position!(builder, LLVM.before(inst))
        known = get!(Vector{LLVM.Instruction}, reciprocals, b)
        i = findfirst(r -> LLVM.dominates(domtree, LLVM.parent(r), LLVM.parent(inst)), known)
        if i === nothing
            r = call!(builder, rcp_type(), rcp, LLVM.Value[b])
            # The error of the reciprocal, `b * r - 1`, is infinite for a subnormal `b`, and -1 if
            # `r` was flushed. For zeros, infinities and NaN it is NaN, and scaling has no effect.
            err = fma!(builder, mod, b, r, f32(-1))
            wrong = fcmp!(builder, RP.OGT, fabs!(builder, mod, err), f32(0.5))
            store!(builder, or!(builder, load!(builder, bool, needs_scaling), wrong), needs_scaling)
            push!(known, r)
        else
            r = known[i]
        end
        if is_reciprocal(inst)
            q = r
        else
            q = call!(builder, product_type, product, LLVM.Value[a, r])
            _mark_call_readnone!(q)
        end
        copies[q] = copies[inst]
        replace_uses!(inst, q)
        erase!(inst)
    end
    LLVM.dispose(domtree)
    for bb in blocks, inst in collect(bb.instructions)
        # what is promised about a value could be wrong now
        if is_call_to(inst, "llvm.assume")
            erase!(inst)
        elseif LLVM.supports_fast_math(inst)
            inst.fast_math.nnan = inst.fast_math.ninf = false
        end
    end

    # values that are used after the region come from the original or from the copy
    for bb in blocks, inst in collect(bb.instructions)
        haskey(copies, inst) || continue
        later = filter(use -> !(LLVM.parent(use.user) in blocks), collect(inst.uses))
        isempty(later) && continue
        position!(builder, LLVM.before(first(first(f.blocks).instructions)))
        result = alloca!(builder, inst.value_type)
        for value in (inst, copies[inst])
            position!(builder, LLVM.after_def(value))
            store!(builder, value, result)
        end
        for use in later
            user = use.user
            if user isa LLVM.PHIInst
                for (i, (value, pred)) in enumerate(user.incoming)
                    value == inst || continue
                    position!(builder, LLVM.before(LLVM.terminator(pred)))
                    user.operands[i] = load!(builder, inst.value_type, result)
                end
            else
                position!(builder, LLVM.before(user))
                loaded = load!(builder, inst.value_type, result)
                replace_uses!(user, inst, loaded)
            end
        end
    end

    # leave the region through a check
    for (bb, rest) in exits
        check = BasicBlock(f, "division.check")
        move!(check, LLVM.after(bb))
        targets = LLVM.successors(LLVM.terminator(bb))
        foreach(i -> targets[i] == rest && (targets[i] = check), eachindex(targets))
        position!(builder, LLVM.at_end(check))
        branch = br!(builder, load!(builder, bool, needs_scaling), copies[entry], rest)
        branch.metadata["prof"] = MDNode([MDString("branch_weights"), ConstantInt(Int32(1)), ConstantInt(Int32(2000))])
    end
    return length(replaced)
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
