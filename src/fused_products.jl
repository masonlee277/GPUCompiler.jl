# products that are fused with sums
#
# `x * y + z` can be rounded twice or, as a fused multiply-add, once. An assembler like `ptxas`
# decides that by all the code around the sum, so the same formula can give other bits in another
# kernel, or next to a load that was moved. With the functions here, the code that Julia emits
# decides, and neither LLVM nor the assembler can change it.

"""
    fuse_products!(mod::LLVM.Module)

Fuse every sum and difference with the product that is one of its operands, also behind a change
of sign, no matter what else uses the product. Not fused are

- sums of two products, so that equal products cancel and `a * b + c * d` is `c * d + a * b`,
  unless they are written as `muladd(a, b, c * d)`;
- products whose rounding error the same function computes, as `fma(x, y, -(x * y))`. A sum with
  the exact product and that error, like in `Base.TwicePrecision`, would count the error twice.

This has to run before the optimizer changes operands. Afterwards, [`forbid_contraction!`](@ref)
and a back-end that rounds explicitly keep everything else from being fused:

- a product that LLVM only sees after optimization, like one from a branch, from the last round of
  a loop, from a function that isn't inlined, or from memory, which Julia uses for long tuples;
- functions of libraries that are linked later. Their authors have chosen which products are
  rounded: `__nv_powf` loses up to 29 ULP if a product that it uses twice is fused.

Julia itself can make a product visible, if it knows at compile time which way a branch goes or how
many rounds a loop has: `(known ? a * b : d) + c` is fused for a constant `known` and rounded for
one that is only known at run time. The same holds for a `Val` or a static size, and for a loop that
is unrolled in the source.

Code that needs a rounded product can ask for it with an intrinsic like `llvm.nvvm.mul.rn.f`.
`@fastmath` lets LLVM change formulas, so there the result still depends on the optimizer.
"""
function fuse_products!(mod::LLVM.Module)
    instructions = [inst for f in mod.functions for bb in f.blocks for inst in bb.instructions]
    rounded = products_with_error(instructions)
    @dispose builder=IRBuilder() begin
        for inst in instructions
            position!(builder, LLVM.before(inst))
            fused = fused_sum!(builder, mod, inst, rounded)
            fused === nothing && continue
            LLVM.replace_uses!(inst, fused)
            LLVM.erase!(inst)
        end
    end
    return
end

fused_sum!(builder::IRBuilder, mod::LLVM.Module, inst::LLVM.Instruction, rounded) = nothing

fused_sum!(builder::IRBuilder, mod::LLVM.Module, call::LLVM.CallInst, rounded) =
    calls_intrinsic(call, "llvm.fmuladd.") ? fma!(builder, mod, call.arguments...) : nothing

function fused_sum!(builder::IRBuilder, mod::LLVM.Module,
                    sum::Union{LLVM.FAddInst,LLVM.FSubInst}, rounded)
    a, b = sum.operands
    products = [i for (i, value) in enumerate((a, b))
                if first(without_sign(value)) isa LLVM.FMulInst]
    # (Julia writes `muladd` as a product and a sum with the flag `contract`)
    length(products) == 2 && sum.fast_math.contract &&
        filter!(i -> first(without_sign(sum.operands[i])).fast_math.contract, products)
    length(products) == 1 || return nothing
    product, negative = without_sign(sum.operands[only(products)])
    product in rounded && return nothing

    x, y = product.operands
    if only(products) == 1
        z = sum isa LLVM.FSubInst ? fneg!(builder, b) : b
    else
        z = a
        negative ⊻= sum isa LLVM.FSubInst
    end
    return fma!(builder, mod, negative ? fneg!(builder, x) : x, y, z)
end

# the products `x * y` that a call of `fma(x, y, -(x * y))` belongs to, however its signs are written
function products_with_error(instructions)
    errors = Set(factors(call) for call in instructions if computes_error(call))
    return Set(inst for inst in instructions if inst isa LLVM.FMulInst && factors(inst) in errors)
end

computes_error(inst::LLVM.Instruction) = false
function computes_error(call::LLVM.CallInst)
    calls_intrinsic(call, "llvm.fma.", "llvm.fmuladd.") || return false
    x, y, z = call.arguments
    product, negative = without_sign(z)
    product isa LLVM.FMulInst && factors(product) == factors(call) || return false
    return reduce(⊻, last(without_sign(v)) for v in (x, y, product.operands...); init=negative)
end

function calls_intrinsic(call::LLVM.CallInst, names...)
    f = call.called_operand
    return f isa LLVM.Function && any(name -> startswith(f.name, name), names)
end

# both factors of a product or `fma`, in any order and without their signs
factors(product::LLVM.FMulInst) = Set(first(without_sign(x)) for x in product.operands)
factors(fma::LLVM.CallInst) = Set(first(without_sign(x)) for x in fma.arguments[1:2])

# a value behind changes of its sign, and whether they change it
without_sign(value::LLVM.Value) = (value, false)
function without_sign(inst::LLVM.FNegInst)
    value, negative = without_sign(only(inst.operands))
    return value, !negative
end

function fma!(builder::IRBuilder, mod::LLVM.Module, x::LLVM.Value, y::LLVM.Value, z::LLVM.Value)
    T = z.value_type        # (vectors have a function of their own)
    f = LLVM.Function(mod, LLVM.Intrinsic("llvm.fma"), [T])
    return call!(builder, LLVM.FunctionType(T, [T, T, T]), f, [x, y, z])
end

"""
    forbid_contraction!(mod::LLVM.Module)

Take the flag `contract` away from all operations, with which LLVM fuses what it finds next to each
other when it generates code.
"""
function forbid_contraction!(mod::LLVM.Module)
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        Bool(LLVM.API.LLVMCanValueUseFastMathFlags(inst)) && inst.fast_math.contract &&
            (inst.fast_math.contract = false)
    end
    return
end
