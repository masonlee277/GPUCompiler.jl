# 32-bit arithmetic for 64-bit integers with small values
#
# Julia counts and compares in 64 bits, which takes GPUs two instructions and two registers. LLVM
# doesn't change that, as it doesn't consider narrow integers cheaper. This pass computes integers
# in 32 bits if nothing needs their upper half: comparisons, minima, maxima, and conversions to
# floating-point numbers don't if all operands are known to be small, and sums, products, etc.
# don't if their result isn't needed either.
#
# Sizes that are passed to a kernel can have any value as far as the compiler can tell, but the
# caller knows better (`kernel_argument_small_integers`).

const SMALL_INTEGER_BITS = 30

const Interval = Tuple{Int128,Int128}
const INT64_INTERVAL = (Int128(typemin(Int64)), Int128(typemax(Int64)))

fits_int32(range::Interval) = typemin(Int32) <= range[1] && range[2] <= typemax(Int32)
hull(a::Interval, b::Interval) = (min(a[1], b[1]), max(a[2], b[2]))

struct IntegerDemoter
    f::LLVM.Function
    loops::LoopInfo
    domtree::DomTree
    scev::ScalarEvolution
    origins::ArgumentOrigins
    small_arguments::Set{Tuple{Int,Int}}
    builder::IRBuilder
    ranges::Dict{Value,Interval}
    # 64-bit values of which the upper half is needed
    wide::Set{Value}
    narrowed::Dict{Value,Value}
end

is_wide_integer(v::Value) = v.value_type isa LLVM.IntegerType && v.value_type.width == 64

function intrinsic_name(inst::LLVM.Instruction)
    inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function || return ""
    return inst.called_operand.name
end

const MINMAX = ("llvm.smin.i64" => LLVM.IntPredicate.SLT, "llvm.smax.i64" => LLVM.IntPredicate.SGT,
                "llvm.umin.i64" => LLVM.IntPredicate.ULT, "llvm.umax.i64" => LLVM.IntPredicate.UGT)
is_minmax(inst) = any(((name, _),) -> name == intrinsic_name(inst), MINMAX)
minmax_predicate(inst) = only(p for (name, p) in MINMAX if name == intrinsic_name(inst))

# operations of which the lower half of the result only depends on the lower halves of the operands
is_modular(inst::Union{LLVM.AddInst,LLVM.SubInst,LLVM.MulInst,LLVM.AndInst,LLVM.OrInst,
                       LLVM.XorInst,LLVM.PHIInst,LLVM.SelectInst,LLVM.FreezeInst}) =
    is_wide_integer(inst)
is_modular(inst::LLVM.ShlInst) = is_wide_integer(inst) && inst.operands[2] isa ConstantInt &&
                                 convert(UInt64, inst.operands[2]) < 32
is_modular(::Value) = false


## ranges

# the signed values that an integer can have
function interval(d::IntegerDemoter, v::Value)
    v isa ConstantInt && return (Int128(convert(Int64, v)), Int128(convert(Int64, v)))
    haskey(d.ranges, v) && return d.ranges[v]
    range = ConstantRange(d.scev, d.scev[v]; signed=true)
    known = isempty(range) ? INT64_INTERVAL : (Int128(range.signed_min), Int128(range.signed_max))
    d.ranges[v] = known     # in case it depends on itself
    lo, hi = derived_interval(d, v)
    # the sum of two intervals isn't that of the values if they can wrap
    if INT64_INTERVAL[1] <= lo && hi <= INT64_INTERVAL[2]
        known = (max(known[1], lo), min(known[2], hi))
    end
    return d.ranges[v] = known
end

function derived_interval(d::IntegerDemoter, v::Value)
    is_wide_integer(v) || return INT64_INTERVAL
    if v isa Union{LLVM.Argument,LLVM.ExtractValueInst,LLVM.LoadInst}
        origin = v isa LLVM.LoadInst ? address_origin(d.origins, v.pointer_operand) :
                                       aggregate_origin(d.origins, v)
        origin in d.small_arguments || return INT64_INTERVAL
        limit = Int128(1) << SMALL_INTEGER_BITS
        return (-limit, limit)
    elseif v isa Union{LLVM.AddInst,LLVM.SubInst,LLVM.MulInst}
        a, b = interval(d, v.operands[1]), interval(d, v.operands[2])
        v isa LLVM.AddInst && return (a[1] + b[1], a[2] + b[2])
        v isa LLVM.SubInst && return (a[1] - b[2], a[2] - b[1])
        return extrema((a[1] * b[1], a[1] * b[2], a[2] * b[1], a[2] * b[2]))
    elseif v isa LLVM.AndInst
        # the bits of a non-negative number are a bound
        a, b = interval(d, v.operands[1]), interval(d, v.operands[2])
        a[1] >= 0 && b[1] >= 0 && return (Int128(0), min(a[2], b[2]))
        a[1] >= 0 && return (Int128(0), a[2])
        b[1] >= 0 && return (Int128(0), b[2])
        return INT64_INTERVAL
    elseif v isa LLVM.SelectInst
        return hull(interval(d, v.operands[2]), interval(d, v.operands[3]))
    elseif v isa LLVM.FreezeInst
        # (a poison operand could become anything)
        return INT64_INTERVAL
    elseif is_minmax(v)
        a, b = interval(d, v.operands[1]), interval(d, v.operands[2])
        name = intrinsic_name(v)
        signed = startswith(name, "llvm.s") || (a[1] >= 0 && b[1] >= 0)
        signed || return INT64_INTERVAL
        combine = occursin("min", name) ? min : max
        return (combine(a[1], b[1]), combine(a[2], b[2]))
    elseif v isa LLVM.PHIInst
        return phi_interval(d, v)
    end
    return INT64_INTERVAL
end

function phi_interval(d::IntegerDemoter, phi::LLVM.PHIInst)
    loop = d.loops[phi.parent]
    if loop === nothing || loop.header != phi.parent
        return mapreduce(((value, _),) -> interval(d, value), hull, phi.incoming)
    end

    # A counter that steps from its first value to the bound that it is compared with at the only
    # exit of the loop. If the loop goes on for as long as the counter is less, or greater, then no
    # step starts beyond the bound. If it goes on until they are equal, the counter could miss the
    # bound, but then it overflows, which the flags on the addition say can't happen.
    recurrence = d.scev[phi]
    recurrence isa SCEVAddRecExpr && recurrence.affine || return INT64_INTERVAL
    step = step_recurrence(d.scev, recurrence)
    step isa SCEVConstant || return INT64_INTERVAL
    step = Int128(convert(Int64, step.value))
    loop.latch === nothing && return INT64_INTERVAL
    exits = [bb for bb in d.f.blocks
             if bb in loop && any(succ -> !(succ in loop), bb.terminator.successors)]
    length(exits) == 1 && only(exits) in (loop.latch, loop.header) || return INT64_INTERVAL
    exit = only(exits).terminator
    exit isa LLVM.BrInst && exit.condition isa LLVM.ICmpInst || return INT64_INTERVAL
    next = only(value for (value, bb) in phi.incoming if bb == loop.latch)
    next isa LLVM.AddInst || return INT64_INTERVAL
    first_value = mapreduce(value -> interval(d, value), hull,
                            [value for (value, bb) in phi.incoming if bb != loop.latch])

    compared, bound = exit.condition.operands
    (compared == phi || compared == next) && is_loop_invariant(loop, bound) || return INT64_INTERVAL
    last_value = interval(d, bound)
    no_overflow = LLVM.nsw(next) ||
                  LLVM.nuw(next) && step > 0 && first_value[1] >= 0 && last_value[1] >= 0

    # does the loop go on for as long as the counter is before the bound?
    stays = exit.successors[1] in loop
    P = LLVM.IntPredicate
    predicate = exit.condition.predicate
    towards = if predicate in (P.EQ, P.NE)
        no_overflow && (predicate == P.NE) == stays
    elseif predicate in (P.SLT, P.SLE)
        stays == (step > 0)
    elseif predicate in (P.SGT, P.SGE)
        stays == (step < 0)
    else
        false
    end
    towards || return INT64_INTERVAL
    lo, hi = hull(first_value, last_value)
    return (lo - abs(step), hi + abs(step))
end


## demotion

# whether an instruction gives the same result with the lower halves of its operands
function is_narrowable(d::IntegerDemoter, inst::LLVM.Instruction)
    if inst isa LLVM.ICmpInst || is_minmax(inst)
        a, b = inst.operands[1], inst.operands[2]
        return is_wide_integer(a) && fits_int32(interval(d, a)) && fits_int32(interval(d, b))
    elseif inst isa LLVM.SIToFPInst
        return is_wide_integer(inst.operands[1]) && fits_int32(interval(d, inst.operands[1]))
    elseif inst isa LLVM.UIToFPInst
        range = is_wide_integer(inst.operands[1]) ? interval(d, inst.operands[1]) : INT64_INTERVAL
        return fits_int32(range) && range[1] >= 0
    elseif inst isa LLVM.TruncInst
        return is_wide_integer(inst.operands[1]) && inst.value_type.width <= 32
    end
    return false
end

# find the values of which the upper half is needed
function find_wide_values!(d::IntegerDemoter)
    worklist = Value[]
    need!(v) = is_wide_integer(v) && !(v isa LLVM.Constant) && !(v in d.wide) &&
               (push!(d.wide, v); push!(worklist, v))
    for bb in d.f.blocks, inst in bb.instructions
        is_modular(inst) || is_narrowable(d, inst) || foreach(need!, inst.operands)
    end
    while !isempty(worklist)
        v = pop!(worklist)
        v isa LLVM.Instruction && (is_modular(v) || is_minmax(v)) && foreach(need!, v.operands)
    end
    return
end

# the lower half of a value
function narrow!(d::IntegerDemoter, v::Value)
    T = LLVM.Int32Type()
    v isa ConstantInt && return ConstantInt(T, convert(Int64, v) % Int32)
    haskey(d.narrowed, v) && return d.narrowed[v]
    b = d.builder
    if v isa LLVM.PHIInst && !(v in d.wide)
        position!(b, LLVM.before(v))
        new = d.narrowed[v] = phi!(b, T)
        for (value, bb) in v.incoming
            push!(new.incoming, (narrow!(d, value), bb))
        end
        return new
    end

    operands = if v in d.wide || !(v isa LLVM.Instruction)
        nothing
    elseif v isa LLVM.ZExtInst || v isa LLVM.SExtInst
        width = v.operands[1].value_type.width
        width == 32 && return d.narrowed[v] = v.operands[1]
        width < 32 ? Value[] : nothing
    elseif v isa LLVM.SelectInst
        [v.operands[1], narrow!(d, v.operands[2]), narrow!(d, v.operands[3])]
    elseif is_modular(v) || is_minmax(v) && is_narrowable(d, v)
        [narrow!(d, v.operands[n]) for n in 1:(is_minmax(v) ? 2 : length(v.operands))]
    end
    position!(b, v isa LLVM.PHIInst ? LLVM.after_phis(v.parent) :
                 v isa LLVM.Instruction ? LLVM.after_def(v) : LLVM.after_phis(d.f.entry))
    new = operands === nothing ? trunc!(b, v, T) :
          v isa LLVM.ZExtInst ? zext!(b, v.operands[1], T) :
          v isa LLVM.SExtInst ? sext!(b, v.operands[1], T) :
          v isa LLVM.SelectInst ? select!(b, operands...) :
          v isa LLVM.AddInst ? add!(b, operands...) :
          v isa LLVM.SubInst ? sub!(b, operands...) :
          v isa LLVM.MulInst ? mul!(b, operands...) :
          v isa LLVM.ShlInst ? shl!(b, operands...) :
          v isa LLVM.AndInst ? and!(b, operands...) :
          v isa LLVM.OrInst ? or!(b, operands...) :
          v isa LLVM.XorInst ? xor!(b, operands...) :
          v isa LLVM.FreezeInst ? freeze!(b, operands...) :
          select!(b, icmp!(b, minmax_predicate(v), operands...), operands...)
    return d.narrowed[v] = new
end

# emit a version of an instruction that uses the lower halves of its operands
function demoted(d::IntegerDemoter, inst::LLVM.Instruction)
    b = d.builder
    operands = [narrow!(d, v) for v in inst.operands[1:(inst isa LLVM.ICmpInst ? 2 : 1)]]
    position!(b, LLVM.before(inst))
    return if inst isa LLVM.ICmpInst
        icmp!(b, inst.predicate, operands...)
    elseif inst isa LLVM.TruncInst
        inst.value_type.width == 32 ? only(operands) : trunc!(b, only(operands), inst.value_type)
    else
        sitofp!(b, only(operands), inst.value_type)
    end
end

function demote_integers!(@nospecialize(job::CompilerJob), f::LLVM.Function,
                          am::LLVM.FunctionAnalysisManager)
    args = classify_arguments(job, f.function_type; post_optimization=true)
    params = Dict{LLVM.Argument,Int}(f.parameters[arg.idx] => arg.idx
                                     for arg in args if arg.idx !== nothing)
    first_arg = kernel_state_type(job) === Nothing ? 0 : 1
    small = Set{Tuple{Int,Int}}()
    for (arg, offset) in something(kernel_argument_small_integers(job), ())
        idx = args[arg + first_arg].idx
        idx === nothing || push!(small, (idx, offset))
    end

    origins = ArgumentOrigins(f.parent.datalayout, params, Dict{LLVM.Value,Any}())
    @dispose builder=IRBuilder() begin
        d = IntegerDemoter(f, am[LoopInfo], am[DomTree], am[ScalarEvolution], origins, small,
                           builder, Dict(), Set{Value}(), Dict())
        find_wide_values!(d)
        insts = observers(f)
        roots = [inst for bb in f.blocks for inst in bb.instructions
                 if is_narrowable(d, inst) && !is_minmax(inst)]
        replaced = Dict{Value,Value}(inst => demoted(d, inst) for inst in roots)
        if !makes_equal(insts, d.domtree, f.parent.datalayout, replaced)
            forms = LinearForms(f.parent.datalayout; replaced)
            foreach(inst -> replace_uses!(inst, replacement(forms, inst)), roots)
            foreach(LLVM.erase!, roots)
        end
        return !isempty(roots)
    end
end

function DemoteIntegersPass(@nospecialize(job::CompilerJob), entry::String)
    function demote_kernel!(f, am)
        changed = f.name == entry && demote_integers!(job, f, am)
        return changed ? PreservedAnalyses(CFGAnalyses) : PreservedAnalyses(AllAnalyses)
    end
    return FunctionPass("GPUDemoteIntegers", demote_kernel!; analyses=true)
end

function demote_integers!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry)
    entry isa String && job.config.kernel && demotes_integers(job.config.target) &&
        !launches_itself(mod, entry) || return
    @dispose pb=PassBuilder() begin
        pass = DemoteIntegersPass(job, entry)
        register!(pb, pass)
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, pass)
            add!(fpm, EarlyCSEPass())
            add!(fpm, ADCEPass())
        end
        run!(pb, mod)
    end
    return
end
