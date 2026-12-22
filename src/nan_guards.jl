# Conversions of NaN to an integer
#
# `fptosi` is undefined for NaN, so code that can meet one replaces it by zero before it converts. The
# instruction of the GPU returns zero for NaN anyway, but LLVM has no way to know that. So here the
# conversion becomes a call of the instruction itself, and the guard is left out.

# `x` if `guarded` is `isnan(x) ? 0 : x`, or nothing
function unguarded(guarded::LLVM.Value)
    guarded isa LLVM.SelectInst || return nothing
    cond, chosen, other = guarded.operands
    cond isa LLVM.FCmpInst && cond.predicate in (RP.ORD, RP.UNO) || return nothing
    x, zero = cond.predicate == RP.ORD ? (chosen, other) : (other, chosen)
    zero isa LLVM.ConstantFP && iszero(convert(Float32, zero)) || return nothing
    # compared with itself, or with a number
    is_number(v) = v isa LLVM.ConstantFP && !isnan(convert(Float32, v))
    a, b = cond.operands
    return (a == x && (b == x || is_number(b))) || (b == x && is_number(a)) ? x : nothing
end

"""
    drop_nan_guards!(f::LLVM.Function)

Convert `float`s to `i32` without replacing NaN by zero first. Return the number of guards dropped.
"""
function drop_nan_guards!(f::LLVM.Function)
    mod = LLVM.parent(f)
    dropped = 0
    @dispose builder=IRBuilder() begin
        for bb in f.blocks, inst in collect(bb.instructions)
            name = inst isa LLVM.FPToSIInst ? "llvm.nvvm.f2i.rz" :
                   inst isa LLVM.FPToUIInst ? "llvm.nvvm.f2ui.rz" : continue
            guarded = inst.operands[1]
            is_f32(guarded) && inst.value_type == LLVM.Int32Type() || continue
            x = unguarded(guarded)
            x === nothing && continue
            type = LLVM.FunctionType(LLVM.Int32Type(), [LLVM.FloatType()])
            position!(builder, LLVM.before(inst))
            conversion = _declare_pure_intrinsic!(mod, name, type)
            replace_uses!(inst, call!(builder, type, conversion, LLVM.Value[x]))
            erase!(inst)
            cond = guarded.operands[1]
            isempty(guarded.uses) && erase!(guarded)
            isempty(cond.uses) && erase!(cond)
            dropped += 1
        end
    end
    return dropped
end

function drop_nan_guards!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module)
    target = job.config.target
    is_enabled(target, "F54") && is_enabled(target, "F54nan") || return
    for f in mod.functions
        isdeclaration(f) || drop_nan_guards!(f)
    end
    return
end
