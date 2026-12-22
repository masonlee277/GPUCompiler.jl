# `llvm.minimum` and `llvm.maximum` without an instruction for them
#
# These return NaN if an operand is one, and order -0 before +0. `min.NaN.f32` and `max.NaN.f32` do that
# from sm_80 on. For the other types and devices, LLVM expands a call into nine instructions, because it
# doesn't use that `min` and `max` order the zeros, too. Three are enough, or two with a constant operand.

const NAN_PROPAGATING_MINMAX = Dict("llvm.minimum.f32" => (:min, Float32), "llvm.maximum.f32" => (:max, Float32),
                                    "llvm.minimum.f64" => (:min, Float64), "llvm.maximum.f64" => (:max, Float64))

# Is `op(x, c)` the same as `x < c ? x : c`, or with `>` for `max`? If both are zero, that returns `c`.
is_ordered_by_comparison(op::Symbol, c) =
    !isnan(c) && (!iszero(c) || signbit(c) == (op === :min))

function split_minmax!(call::LLVM.CallInst, op::Symbol, T::Type)
    mod = LLVM.parent(LLVM.parent(LLVM.parent(call)))
    x, y = call.operands[1], call.operands[2]
    x isa LLVM.ConstantFP && ((x, y) = (y, x))
    @dispose builder=IRBuilder() begin
        position!(builder, LLVM.before(call))
        # both comparisons are true for NaN
        new = if y isa LLVM.ConstantFP && is_ordered_by_comparison(op, convert(T, y))
            select!(builder, fcmp!(builder, op === :min ? LLVM.RealPredicate.ULT : LLVM.RealPredicate.UGT, x, y), x, y)
        else
            number = LLVM.Function(mod, LLVM.Intrinsic("llvm.$(op)num"), LLVMType[call.value_type])
            is_nan = fcmp!(builder, LLVM.RealPredicate.UNO, x, y)
            select!(builder, is_nan, ConstantFP(call.value_type, NaN), call!(builder, number.function_type, number, LLVM.Value[x, y]))
        end
        replace_uses!(call, new)
        erase!(call)
    end
end

"""
    split_minmax!(mod::LLVM.Module, types)

Replace calls of `llvm.minimum` and `llvm.maximum` for the given types. Return how many.
"""
function split_minmax!(mod::LLVM.Module, types)
    count = 0
    for (name, (op, T)) in NAN_PROPAGATING_MINMAX
        T in types && haskey(mod.functions, name) || continue
        intrinsic = mod.functions[name]
        for call in collect(intrinsic.users)
            call isa LLVM.CallInst && call.called_operand == intrinsic || continue
            split_minmax!(call, op, T)
            count += 1
        end
    end
    return count
end

function split_minmax!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module)
    target = job.config.target
    is_enabled(target, "F54") && is_enabled(target, "F54minmax") || return
    split_minmax!(mod, target.cap >= v"8.0" && target.ptx >= v"7.0" ? (Float64,) : (Float32, Float64))
    return
end
