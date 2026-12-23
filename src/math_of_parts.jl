# parts of a kernel whose divisions, square roots and functions have another accuracy than the rest
#
# `prec_div`, `math_diet` and `shared_recip` say how a kernel divides and computes roots, exponentials
# and powers. A kernel that is made of others has to do so in each part as the kernel did that it comes
# from. [`with_math`](@ref) calls such a part.
#
# What a part does in another way than the rest is hidden from LLVM: `x / y` is a call of a function
# that LLVM doesn't know until the optimizer is done, and becomes a division again when it is lowered.
# A flag or metadata on the division wouldn't do. LLVM drops them, e.g. where it replaces two divisions
# of the same numbers by one, and then one of the two gets other bits. Two calls of different functions
# stay two. An exact division has the same bits whether LLVM folds it or the GPU computes it, so the part
# with the least accurate divisions should be the one that isn't hidden, i.e. the options of the kernel.

struct MathOptions
    prec_div::Int
    math_diet::Symbol
    shared_recip::Symbol
end
MathOptions(target::PTXCompilerTarget) =
    MathOptions(target.prec_div, target.math_diet, target.shared_recip)

const EXACT = MathOptions(2, :none, :none)

Base.print(io::IO, math::MathOptions) =
    print(io, math.prec_div, '.', math.math_diet, '.', math.shared_recip)
function Base.parse(::Type{MathOptions}, name::AbstractString)
    prec_div, math_diet, shared_recip = split(name, '.')
    return MathOptions(parse(Int, prec_div), Symbol(math_diet), Symbol(shared_recip))
end

"""
    accuracy_loss(math::MathOptions)

A number that is larger for options which lose more accuracy. Of kernels that become one, the options
of the one with the largest number should be those of the new kernel, see [`with_math`](@ref).
"""
accuracy_loss(math::MathOptions) = 8 * !(math.math_diet in (:none, :exact_0ulp)) +
                                   2 * (2 - math.prec_div) + (math.shared_recip !== :none)

const PART = "gpucompiler.math."            # a call of this begins a part
const HIDDEN = "llvm.gpucompiler."          # (LLVM takes calls of `llvm.` for cheap, and not for something to inline)

"""
    with_math(f, ::Val{name}, arguments...)

`f(arguments...)` in GPU code, with the accuracy of a kernel that was compiled with other [`MathOptions`](@ref).
Their `Symbol` is the `name`, or `nothing` for those of the kernel. All functions that `f` calls have it, too, but for those that are called
through another `with_math`. Types can't be among the arguments, as Julia doesn't specialize on them here.
"""
@noinline function with_math(f::F, name::Val, arguments::Vararg{Any,N}) where {F,N}
    begin_part(name)
    return f(arguments...)
end
@inline with_math(f, ::Val{nothing}, arguments...) = f(arguments...)

@generated begin_part(::Val{name}) where name = quote
    Base.@_inline_meta
    ccall($("extern $PART$(parse(MathOptions, String(name)))"), llvmcall, Cvoid, ())
end

# Give each part functions of its own, and hide what it computes in another way than the kernel.
# Runs before the optimizer, on the module with all libraries.
function separate_parts!(mod::LLVM.Module, whole::MathOptions; ftz::Bool=false)
    parts = Pair{MathOptions,Vector{LLVM.Function}}[]
    for marker in filter(f -> startswith(f.name, PART), collect(mod.functions))
        calls = [use.user::LLVM.CallInst for use in marker.uses]
        push!(parts, parse(MathOptions, chopprefix(marker.name, PART)) =>
                     unique(LLVM.parent(LLVM.parent(call)) for call in calls))
        foreach(erase!, calls)
        erase!(marker)
    end
    beginnings = reduce(vcat, map(last, parts); init=LLVM.Function[])
    for f in beginnings
        delete!(f.function_attributes, EnumAttribute("noinline"))
        push!(f.function_attributes, EnumAttribute("alwaysinline"))
    end
    for (math, part) in parts
        math == whole && continue
        # (the functions of libdevice last, as options replace some of them by their names)
        own_callees!(part, math, f -> !(f in beginnings) && !startswith(f.name, "__nv_"))
        apply_transcendental_diet_pre_opt!(mod, math.math_diet; ftz, functions=part)
        own_callees!(part, math, f -> !(f in beginnings))
        hide_math!(part, math)
    end
    return
end

name_in_part(name, math::MathOptions) = string(name, '_', replace(string(math), '.' => '_'))

# Have these functions call copies of the functions that they call, directly or not, and add the copies
function own_callees!(part::Vector{LLVM.Function}, math::MathOptions, is_copied)
    copies = Dict{LLVM.Function,LLVM.Function}()
    for f in part, bb in f.blocks, call in bb.instructions      # (`part` grows meanwhile)
        call isa LLVM.CallInst || continue
        callee = call.called_operand
        callee isa LLVM.Function && !isdeclaration(callee) && !(callee in part) && is_copied(callee) || continue
        call.called_operand = get!(copies, callee) do
            copy = clone(callee)
            copy.name = name_in_part(callee.name, math)
            copy.linkage = LLVM.Linkage.Internal
            push!(part, copy)
            copy
        end
    end
    return
end

# The operations whose accuracy the options choose. LLVM turns the intrinsics, which libdevice has, into the
# others. Those with the flag `afn` have an accuracy of their own.
chosen_math(inst::LLVM.Instruction) = nothing
chosen_math(inst::LLVM.FDivInst) = inst.fast_math.afn ? nothing : ("fdiv", collect(inst.operands))
function chosen_math(call::LLVM.CallInst)
    calls_intrinsic(call, "llvm.nvvm.div.rn.f") && return "fdiv", collect(call.arguments)
    calls_intrinsic(call, "llvm.nvvm.sqrt.rn.f") && return "sqrt", collect(call.arguments)
    calls_intrinsic(call, "llvm.sqrt.") && !call.fast_math.afn && return "sqrt", collect(call.arguments)
    return nothing
end

function hide_math!(functions, math::MathOptions)
    @dispose builder=IRBuilder() begin
        for f in functions, bb in f.blocks, inst in collect(bb.instructions)
            T = inst.value_type
            (T isa LLVM.VectorType ? T.element_type : T) == LLVM.FloatType() || continue
            chosen = chosen_math(inst)
            chosen === nothing && continue
            name, arguments = chosen
            type = LLVM.FunctionType(T, [T for _ in arguments])
            hidden = _declare_pure_intrinsic!(LLVM.parent(f), "$HIDDEN$name.$math.$T", type)
            append!(hidden.function_attributes, [EnumAttribute("willreturn"), EnumAttribute("speculatable")])
            position!(builder, LLVM.before(inst))
            replace_uses!(inst, call!(builder, type, hidden, arguments))
            erase!(inst)
        end
    end
    return
end

# Turn what `hide_math!` has hidden for these options into operations again, and simplify them as
# the optimizer would have done
function reveal_math!(mod::LLVM.Module, math::MathOptions)
    @dispose builder=IRBuilder() begin
        for f in collect(mod.functions)
            startswith(f.name, HIDDEN) && math_of_hidden(f) == math || continue
            for use in collect(f.uses)
                call = use.user::LLVM.CallInst
                position!(builder, LLVM.before(call))
                T = call.value_type
                revealed = if length(call.arguments) == 2
                    fdiv!(builder, call.arguments...)
                else
                    call!(builder, LLVM.FunctionType(T, [T]),
                          LLVM.Function(mod, LLVM.Intrinsic("llvm.sqrt"), [T]), collect(call.arguments))
                end
                replace_uses!(call, revealed)
                erase!(call)
            end
            erase!(f)
        end
    end
    run!(InstCombinePass(), mod)
    return
end

math_of_hidden(f::LLVM.Function) =
    parse(MathOptions, join(split(chopprefix(f.name, HIDDEN), '.')[2:4], '.'))

# the options of the parts from which something is hidden
hidden_math(mod::LLVM.Module) = unique(math_of_hidden(f) for f in mod.functions if startswith(f.name, HIDDEN))

@public MathOptions, with_math, accuracy_loss

# Choose the instructions for divisions, square roots and some functions. Where there are parts, those of
# each part by themselves, the least accurate ones first, as options also change what more accurate ones
# have chosen. There an approximate operation doesn't stay one with a flag: back-ends drop that, too, if
# there is an exact one of the same numbers.
function lower_math!(mod::LLVM.Module, target::PTXCompilerTarget)
    whole, parts = MathOptions(target), hidden_math(mod)
    isempty(parts) && return lower_math!(mod, target, whole; explicit=false)
    hide_math!(collect(mod.functions), whole)
    for math in sort!(unique([whole; parts]); by=accuracy_loss, rev=true)
        reveal_math!(mod, math)
        lower_math!(mod, target, math; explicit=true,
                    powf=math == whole ? "__nv_powf" : name_in_part("__nv_powf", math))
        lower_approx_math!(mod; reciprocal_in_ptx=true)
        hide_math!(collect(mod.functions), EXACT)       # what is left is exact, also behind the next options
    end
    reveal_math!(mod, EXACT)
    get!(mod.metadata, "gpucompiler.explicit_divisions")
    return
end

function lower_math!(mod::LLVM.Module, target::PTXCompilerTarget, math::MathOptions; explicit::Bool,
                     powf::String="__nv_powf")
    if math.math_diet !== :none
        apply_transcendental_diet_post_opt!(mod, math.math_diet; ftz=target.ftz, powf)
    end
    if math.shared_recip !== :none
        shared_divisor_recip!(mod, math.shared_recip)
    end
    if !target.fastmath
        if math.prec_div == 0 && is_enabled(target, "F54div")
            # (with `ftz`, back-ends select an instruction with `.ftz` for the flag)
            target.ftz ? lower_fdiv!(mod, "llvm.nvvm.div.approx.f") : approximate_fdiv!(mod)
        elseif math.prec_div < 2 && (explicit || target.backend !== :nvvm)      # (libNVVM has an option for it)
            lower_fdiv!(mod, "llvm.nvvm.div.full")
        end
    end
    return
end
