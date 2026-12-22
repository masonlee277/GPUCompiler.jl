# Exact division by a divisor that several divisions share
#
# `div.rn` computes `a / b` from the hardware's approximate reciprocal of `b`, and corrects it with
# fused multiply-adds until the result is correctly rounded. First it checks that both operands are
# in the range where that works, and calls a subroutine if not. The back-end repeats all of this
# for each division. Here, divisions by the same `b` share the reciprocal and one check, and
# a check that the ranges of the operands prove is left out. The steps are the ones `div.rn` takes:
#
#     y0 = rcp.approx(b);  y = y0 + y0 * (1 - b * y0)         once for each divisor
#     q0 = a * y;          q = q0 - y * (b * q0 - a)          for each division
#
# If `a / b` is a multiple of the smallest normal number that is large enough, `b * q0 - a` is
# exact, and so is the result. Other operands are left to `div.rn`, in a block of their own.
#
# A check for each division would cost as many instructions as the shared reciprocal saves. So
# divisions that need a check are only replaced in runs: divisions of one block that can be done
# next to each other.

# bounds within which the steps are exact. The remainder `b * q0 - a` is a multiple of
# `ulp(b) * ulp(q)`, which has to be a number that is not flushed to zero.
struct ExactDivisionBounds
    divisor_low::Float32
    divisor_high::Float32
    quotient_low::Float32
end
exact_division_bounds(ftz::Bool) = ftz ? ExactDivisionBounds(2f0^-15, 2f0^60, 2f0^-64) :
                                         ExactDivisionBounds(2f0^-30, 2f0^60, 2f0^-72)

# which checks a division needs, as its operands are not known to be in range
struct DivisionChecks
    divisor::Bool
    quotient::Bool
    zero::Bool          # may the numerator be zero? The quotient is too small then, but exact
end
needs_check(c::DivisionChecks) = c.divisor || c.quotient

# a reciprocal, and what is known about its divisor. A condition that is not needed is `nothing`.
struct SharedReciprocal
    value::LLVM.Value
    in_range::Union{Nothing,LLVM.Value}
    positive::Union{Nothing,LLVM.Value}
end

is_exact_division(inst::LLVM.Instruction) =
    inst isa LLVM.FDivInst && is_f32(inst) && !inst.fast_math.afn && !inst.fast_math.arcp

"""
    share_exact_divisions!(f::LLVM.Function; share=true, ranges=true, ftz)

Replace IEEE divisions by the steps above, with the same result for every operand. With `share`,
do so for runs of divisions that share divisors. With `ranges`, leave out the checks that the
ranges of the operands prove, and also replace single divisions that need no check.
Return the number of divisions replaced.
"""
function share_exact_divisions!(f::LLVM.Function; share::Bool=true, ranges::Bool=true,
                                ftz::Bool=flushes_subnormals(f))
    divisions = [inst for bb in f.blocks for inst in bb.instructions if is_exact_division(inst)]
    isempty(divisions) && return 0
    bounds = exact_division_bounds(ftz)
    checks = Dict{LLVM.FDivInst,DivisionChecks}()
    runs, groups = LLVM.DomTree(f) do domtree
        analysis = ranges ? analyze_ranges(f, domtree; ftz) : nothing
        for inst in divisions
            checks[inst] = needed_checks(analysis, inst, bounds)
        end
        found = share ? reduce(vcat, [division_runs(bb, checks) for bb in f.blocks]) :
                        Vector{LLVM.FDivInst}[]
        replaced = Set{LLVM.FDivInst}(Iterators.flatten(found))
        union!(replaced, (inst for inst in divisions if !needs_check(checks[inst])))
        found, group_divisions(f, domtree, replaced)
    end
    isempty(groups) && return 0
    reciprocals = Dict{LLVM.FDivInst,SharedReciprocal}()
    @dispose builder=IRBuilder() begin
        for group in groups
            reciprocal = emit_reciprocal!(builder, group, checks, bounds)
            foreach(inst -> reciprocals[inst] = reciprocal, group)
        end
        for run in runs
            emit_run!(builder, run, reciprocals, checks, bounds)
        end
        for inst in keys(reciprocals)
            needs_check(checks[inst]) && continue
            position!(builder, LLVM.before(inst))
            replace_uses!(inst, emit_quotient!(builder, inst, reciprocals[inst]))
        end
        for inst in keys(reciprocals)
            needs_check(checks[inst]) || erase!(inst)
        end
    end
    return length(reciprocals)
end

function needed_checks(a::Union{Nothing,FPRangeAnalysis}, inst::LLVM.FDivInst, bounds)
    a === nothing && return DivisionChecks(true, true, true)
    x, y = (flushed(range_at(a, v, LLVM.parent(inst)), a.ftz) for v in inst.operands)
    divisor = !has_number(y) || y.nan || y.absmin <= bounds.divisor_low ||
              largest_magnitude(y) >= bounds.divisor_high
    q = range_div(x, y)
    quotient = divisor || !has_number(q) || q.nan || q.absmin <= bounds.quotient_low ||
               largest_magnitude(q) == Inf32
    return DivisionChecks(divisor, quotient, quotient && has_zero(x))
end

# Runs of divisions that need a check, can be moved to the last one of them, and divide by each
# divisor at least twice. What uses a quotient is moved behind the run, so it cannot be
# an access to memory or another such division.
function division_runs(bb::LLVM.BasicBlock, checks)
    runs = [LLVM.FDivInst[]]
    uses = Set{LLVM.Value}()        # the run, and what depends on it
    movable = true
    for inst in bb.instructions
        depends = any(in(uses), inst.operands)
        if inst isa LLVM.FDivInst && haskey(checks, inst) && needs_check(checks[inst])
            if depends || !movable
                push!(runs, LLVM.FDivInst[])
                empty!(uses)
                movable = true
            end
            push!(last(runs), inst)
            push!(uses, inst)
        elseif depends
            push!(uses, inst)
            movable &= !(LLVM.may_read_from_memory(inst) || LLVM.may_have_side_effects(inst))
        end
    end
    for run in runs
        divisors = [inst.operands[2] for inst in run]
        filter!(inst -> count(==(inst.operands[2]), divisors) > 1, run)
    end
    return filter!(!isempty, runs)
end

# Group divisions by divisor, so that the first one of a group dominates the others.
function group_divisions(f::LLVM.Function, domtree::LLVM.DomTree, divisions)
    groups = Dict{LLVM.Value,Vector{Vector{LLVM.FDivInst}}}()
    for bb in blocks_in_reverse_postorder(f), inst in bb.instructions
        inst in divisions || continue
        candidates = get!(Vector{Vector{LLVM.FDivInst}}, groups, inst.operands[2])
        i = findfirst(g -> LLVM.dominates(domtree, LLVM.parent(first(g)), bb), candidates)
        i === nothing ? push!(candidates, [inst]) : push!(candidates[i], inst)
    end
    return collect(Iterators.flatten(values(groups)))
end

rcp_type() = LLVM.FunctionType(LLVM.FloatType(), [LLVM.FloatType()])
fma_type() = LLVM.FunctionType(LLVM.FloatType(), fill(LLVM.FloatType(), 3))
module_of(inst::LLVM.Instruction) = LLVM.parent(LLVM.parent(LLVM.parent(inst)))

function fma!(builder::IRBuilder, mod::LLVM.Module, x, y, z)
    fma = _declare_pure_intrinsic!(mod, "llvm.fma.f32", fma_type())
    return call!(builder, fma_type(), fma, LLVM.Value[x, y, z])
end
function fabs!(builder::IRBuilder, mod::LLVM.Module, x)
    fabs = _declare_pure_intrinsic!(mod, "llvm.fabs.f32", rcp_type())
    return call!(builder, rcp_type(), fabs, LLVM.Value[x])
end
f32(x) = ConstantFP(LLVM.FloatType(), Float32(x))

function emit_reciprocal!(builder::IRBuilder, group, checks, bounds)
    b = first(group).operands[2]
    mod = module_of(first(group))
    position!(builder, LLVM.before(first(group)))
    rcp = _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.f", rcp_type())
    y0 = call!(builder, rcp_type(), rcp, LLVM.Value[b])
    y = fma!(builder, mod, y0, fma!(builder, mod, fneg!(builder, b), y0, f32(1)), y0)
    in_range = if any(inst -> checks[inst].divisor, group)
        size = fabs!(builder, mod, b)
        and!(builder, fcmp!(builder, RP.OGT, size, f32(bounds.divisor_low)),
                      fcmp!(builder, RP.OLT, size, f32(bounds.divisor_high)))
    end
    positive = any(inst -> checks[inst].zero, group) ? fcmp!(builder, RP.OGT, b, f32(0)) : nothing
    return SharedReciprocal(y, in_range, positive)
end

function emit_quotient!(builder::IRBuilder, inst::LLVM.FDivInst, reciprocal::SharedReciprocal)
    a, b = inst.operands
    y = reciprocal.value
    a isa LLVM.ConstantFP && convert(Float32, a) == 1 && return y   # the steps of `rcp.rn`
    mod = module_of(inst)
    q0 = fmul!(builder, a, y)
    remainder = fma!(builder, mod, b, q0, fneg!(builder, a))
    return fma!(builder, mod, fneg!(builder, y), remainder, q0)
end

# is `q` exact, given that the divisor is in range?
function emit_check!(builder::IRBuilder, inst::LLVM.FDivInst, q::LLVM.Value,
                     reciprocal::SharedReciprocal, checks::DivisionChecks, bounds)
    # false for NaN, which out of range operands can give
    exact = fcmp!(builder, RP.OGT, fabs!(builder, module_of(inst), q), f32(bounds.quotient_low))
    checks.zero || return exact
    # with a negative divisor, the steps lose the sign of a zero
    zero = fcmp!(builder, RP.OEQ, inst.operands[1], f32(0))
    return or!(builder, exact, and!(builder, zero, reciprocal.positive))
end

function emit_run!(builder::IRBuilder, run, reciprocals, checks, bounds)
    # move the run to its last division, and what uses it behind that
    uses = Set{LLVM.Value}()
    behind = LLVM.Instruction[]
    started = false
    for inst in collect(LLVM.parent(last(run)).instructions)
        started |= inst == first(run)
        started || continue
        if inst in run
            push!(uses, inst)
            inst == last(run) && break
        elseif any(in(uses), inst.operands)
            push!(uses, inst)
            push!(behind, inst)
        end
    end
    foreach(inst -> move!(inst, LLVM.after(last(run))), Iterators.reverse(behind))
    foreach(inst -> move!(inst, LLVM.before(last(run))), run[1:end-1])

    position!(builder, LLVM.before(first(run)))
    quotients = [emit_quotient!(builder, inst, reciprocals[inst]) for inst in run]
    conditions = LLVM.Value[emit_check!(builder, inst, q, reciprocals[inst], checks[inst], bounds)
                            for (inst, q) in zip(run, quotients) if checks[inst].quotient]
    for reciprocal in unique(inst -> inst.value, reciprocals[inst] for inst in run if checks[inst].divisor)
        push!(conditions, reciprocal.in_range)
    end
    exact = foldl((x, y) -> and!(builder, x, y), conditions)

    repeat_fused_products!(first(run))
    head = LLVM.parent(first(run))
    slow = LLVM.split_block_and_insert_if_then!(not!(builder, exact), first(run); weights=(1, 2000))
    position!(builder, LLVM.before(first(run)))
    results = [phi!(builder, LLVM.FloatType()) for _ in run]
    for (inst, q, result) in zip(run, quotients, results)
        replace_uses!(inst, result)
        move!(inst, LLVM.before(slow))
        append!(result.incoming, [(q, head), (inst, LLVM.parent(slow))])
    end
    return
end

# only where the target asks for IEEE division, and no other lowering of it was picked
function share_exact_divisions!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module)
    target = job.config.target
    target.prec_div == 2 && !target.fastmath && target.shared_recip === :none || return
    share = is_enabled(target, "F37")
    ranges = is_enabled(target, "F54") && is_enabled(target, "F54range")
    share || ranges || return
    for f in mod.functions
        isdeclaration(f) || share_exact_divisions!(f; share, ranges)
    end
    return
end
