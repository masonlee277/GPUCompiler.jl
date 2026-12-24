# parts of a kernel whose divisions, square roots and functions have another accuracy than the rest
#
# `prec_div`, `math_diet` and `shared_recip` say how a kernel divides and computes roots, exponentials
# and powers. A kernel that is made of others has to do so in each part as the kernel did that it comes
# from. [`with_math`](@ref) calls such a part. A calculation can also name its accuracy itself, wherever it
# is called, see [`with_accuracy`](@ref).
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

const CALCULATION = "gpucompiler.calculation."      # a call of this begins a calculation that names its accuracy,
const CALCULATION_ENDS = "gpucompiler.calculation_ends"      # and one of this ends it

"""
    with_accuracy(f, ::Val{name}, arguments...)

`f(arguments...)` in GPU code. The calculation has the accuracy `name` in every kernel that it is a part of, and `target.accuracies`
says what that is: pairs of names and [`MathOptions`](@ref). What is in none of these calculations is exact then. A kernel is compiled
without `target.accuracies` at first. If it has such calculations, that ends with [`AccuraciesNeeded`](@ref).
"""
@inline function with_accuracy(f::F, name::Val, arguments::Vararg{Any,N}) where {F,N}
    begin_calculation(name)
    result = f(arguments...)
    end_calculation()
    return result
end

@generated begin_calculation(::Val{name}) where name = quote
    Base.@_inline_meta
    ccall($("extern $CALCULATION$name"), llvmcall, Cvoid, ())
end
@inline end_calculation() = ccall("extern gpucompiler.calculation_ends", llvmcall, Cvoid, ())

"""
    AccuraciesNeeded

Calculations in a kernel name accuracies, and `target.accuracies` was `nothing`. `names` are those, and `shared_memory` is whether the kernel uses any.
Compile it again with the accuracies, or with `()` if the options of the kernel are to hold for all of it.
"""
struct AccuraciesNeeded <: Exception
    names::Vector{Symbol}
    shared_memory::Bool
end
Base.showerror(io::IO, err::AccuraciesNeeded) =
    print(io, "a kernel has calculations with the accuracies ", join(err.names, ", "), ", and it isn't said what those are")

function accuracies_needed(mod::LLVM.Module)
    names = sort!([Symbol(chopprefix(f.name, CALCULATION)) for f in mod.functions if startswith(f.name, CALCULATION)])
    shared_memory = any(g -> LLVM.addrspace(LLVM.value_type(g)) == 3, mod.globals)
    return isempty(names) ? nothing : AccuraciesNeeded(names, shared_memory)
end

# The accuracy of each piece of a kernel, from the calls that begin and end calculations and parts. A piece that is in none has
# that of its function, which `entry` gives.
struct Accuracies
    entry::Dict{LLVM.Function,MathOptions}
    whole::MathOptions
    # (`nothing`: the name says nothing, and the calculation has the accuracy of what is around it)
    named::Dict{String,Union{Nothing,MathOptions}}
end

# The accuracy that begins with this instruction, where it was `now` before, or `nothing` if none does
begins(a::Accuracies, call, now) = nothing
function begins(a::Accuracies, call::LLVM.CallInst, now)
    callee = call.called_operand
    callee isa LLVM.Function || return nothing
    if startswith(callee.name, CALCULATION)
        a.named[callee.name] === nothing || return a.named[callee.name]
        # The options are for another kernel that was joined with this one. Alone, this one has the accuracies that it names
        now == EXACT != a.whole && throw(AccuraciesNeeded([Symbol(chopprefix(callee.name, CALCULATION))], false))
        return now
    end
    startswith(callee.name, PART) && return parse(MathOptions, chopprefix(callee.name, PART))
    return nothing
end
ends(inst) = inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function && inst.called_operand.name == CALCULATION_ENDS

# Does the accuracy matter for this instruction, or for a function that it calls?
function has_math(inst::LLVM.Instruction, seen=Set{LLVM.Function}())
    chosen_math(inst) === nothing || return true
    inst isa LLVM.CallInst && inst.called_operand isa LLVM.Function || return false
    callee = inst.called_operand
    startswith(callee.name, "__nv_") && return true
    (isdeclaration(callee) || callee in seen) && return false
    push!(seen, callee)
    return any(inst -> has_math(inst, seen), (inst for bb in callee.blocks for inst in bb.instructions))
end

# Call `visit(instruction, math)` for all instructions of a function
function each_instruction(visit, a::Accuracies, f::LLVM.Function)
    at_entry = Dict{LLVM.BasicBlock,Union{Nothing,Vector{MathOptions}}}(first(f.blocks) => [get(a.entry, f, a.whole)])
    waiting = [first(f.blocks)]
    while !isempty(waiting)
        bb = pop!(waiting)
        inside = at_entry[bb] === nothing ? nothing : copy(at_entry[bb])
        for inst in bb.instructions
            inside === nothing && break
            math = begins(a, inst, last(inside))
            math === nothing || push!(inside, math)
            ends(inst) && pop!(inside)
        end
        for next in LLVM.successors(LLVM.terminator(bb))
            if !haskey(at_entry, next)
                at_entry[next] = inside
            elseif at_entry[next] != inside && at_entry[next] !== nothing
                at_entry[next] = nothing      # (as in a block that only throws an error, for several calculations)
            else
                continue
            end
            push!(waiting, next)
        end
    end
    for bb in collect(f.blocks)
        inside = get(at_entry, bb, [a.whole])      # (nothing branches to a block without an entry here)
        inside = inside === nothing ? nothing : copy(inside)
        for inst in collect(bb.instructions)
            math = inside === nothing ? nothing : begins(a, inst, last(inside))
            if inside === nothing
                has_math(inst) && error("a calculation that names its accuracy is left in the middle, so it isn't known how accurate `$(string(inst))` should be")
                continue
            end
            if math !== nothing
                push!(inside, math)
            elseif ends(inst)
                pop!(inside)
            else
                visit(inst, last(inside))
            end
        end
    end
    return
end

# Give each part and each calculation functions of its own, and hide what it computes in another way than the kernel.
# Runs before the optimizer, on the module with all libraries. `named`: the accuracies that calculations can name, or `()`, and then they have
# that of the kernel or the part around them.
function separate_parts!(mod::LLVM.Module, whole::MathOptions; ftz::Bool=false, named=())
    markers = filter(f -> startswith(f.name, PART) || startswith(f.name, CALCULATION) || f.name == CALCULATION_ENDS, collect(mod.functions))
    # (without a calculation that names its accuracy, all of the kernel is exact if there are names)
    isempty(markers) && (isempty(named) || whole == EXACT) && return
    parts = unique(LLVM.parent(LLVM.parent(use.user::LLVM.CallInst)) for marker in markers if startswith(marker.name, PART) for use in marker.uses)
    for f in parts
        delete!(f.function_attributes, EnumAttribute("noinline"))
        push!(f.function_attributes, EnumAttribute("alwaysinline"))
    end
    accuracies = Accuracies(Dict{LLVM.Function,MathOptions}(), whole,
                            Dict(f.name => isempty(named) ? nothing : last(named[findfirst(==(Symbol(chopprefix(f.name, CALCULATION))) ∘ first, named)])
                                 for f in markers if startswith(f.name, CALCULATION)))
    if !isempty(named)      # what no calculation has is exact
        for f in mod.functions
            isdeclaration(f) || startswith(f.name, "__nv_") || any(use -> use.user isa LLVM.CallInst, f.uses) || (accuracies.entry[f] = EXACT)
        end
    end

    # (the functions of libdevice last, as options replace some of them by their names)
    own_callees!(mod, accuracies, f -> !(f in parts) && !startswith(f.name, "__nv_"))
    functions = filter(!isdeclaration, collect(mod.functions))
    others = MathOptions[]
    for f in functions
        each_instruction((_, math) -> math == whole || math in others || push!(others, math), accuracies, f)
    end
    for math in others
        of_this = Set{LLVM.Instruction}()
        foreach(f -> each_instruction((inst, its) -> its == math && inst isa LLVM.CallInst && push!(of_this, inst), accuracies, f), functions)
        apply_transcendental_diet_pre_opt!(mod, math.math_diet; ftz, functions, only=in(of_this))
    end
    own_callees!(mod, accuracies, f -> !(f in parts))
    for f in filter(!isdeclaration, collect(mod.functions))
        found = Pair{LLVM.Instruction,MathOptions}[]
        each_instruction((inst, math) -> math == whole || push!(found, inst => math), accuracies, f)
        for (inst, math) in found
            hide_math!(inst, math)
        end
    end
    for marker in markers
        foreach(use -> erase!(use.user::LLVM.CallInst), collect(marker.uses))
        erase!(marker)
    end
    return
end

name_in_part(name, math::MathOptions) = string(name, '_', replace(string(math), '.' => '_'))

# Where the accuracy isn't that of the kernel, call copies of the functions that are called there, directly or not, and add the copies
function own_callees!(mod::LLVM.Module, accuracies::Accuracies, is_copied)
    copies = Dict{Tuple{LLVM.Function,MathOptions},LLVM.Function}()
    functions = filter(!isdeclaration, collect(mod.functions))
    for f in functions      # (it grows meanwhile)
        calls = Pair{LLVM.CallInst,MathOptions}[]
        each_instruction((inst, math) -> inst isa LLVM.CallInst && push!(calls, inst => math), accuracies, f)
        for (call, math) in calls
            callee = call.called_operand
            callee isa LLVM.Function && !isdeclaration(callee) && is_copied(callee) || continue
            math == get(accuracies.entry, callee, accuracies.whole) && continue
            call.called_operand = get!(copies, (callee, math)) do
                copy = clone(callee)
                copy.name = name_in_part(callee.name, math)
                copy.linkage = LLVM.Linkage.Internal
                accuracies.entry[copy] = math
                push!(functions, copy)
                copy
            end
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

hide_math!(functions::Vector{LLVM.Function}, math::MathOptions) =
    foreach(inst -> hide_math!(inst, math), [inst for f in functions for bb in f.blocks for inst in bb.instructions])

function hide_math!(inst::LLVM.Instruction, math::MathOptions)
    T = inst.value_type
    (T isa LLVM.VectorType ? T.element_type : T) == LLVM.FloatType() || return
    chosen = chosen_math(inst)
    chosen === nothing && return
    name, arguments = chosen
    type = LLVM.FunctionType(T, [T for _ in arguments])
    hidden = _declare_pure_intrinsic!(LLVM.parent(LLVM.parent(LLVM.parent(inst))), "$HIDDEN$name.$math.$T", type)
    append!(hidden.function_attributes, [EnumAttribute("willreturn"), EnumAttribute("speculatable")])
    @dispose builder=IRBuilder() begin
        position!(builder, LLVM.before(inst))
        replace_uses!(inst, call!(builder, type, hidden, arguments))
    end
    erase!(inst)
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

@public MathOptions, with_math, with_accuracy, AccuraciesNeeded, accuracy_loss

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
