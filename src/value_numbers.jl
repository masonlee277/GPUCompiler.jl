# which values a back-end can tell to be the same
#
# Back-ends fuse a product with the sum that uses it, unless something else uses that product as
# well. The bits of a result thus depend on whether two equal products are computed once or twice,
# and that on whether what they are computed from is known to be equal. Passes that run after the
# optimizer rewrite integers and addresses, and must not make two of them recognizable as equal
# that weren't before: the back-end would then only load, convert or compare once.

struct ValueNumbers
    # Whether only values that the same operations compute from the same operands have the same
    # number. Otherwise all values do that a back-end could possibly find to be equal.
    strict::Bool
    domtree::DomTree
    forms::LinearForms
    numbers::Dict{Any,Int}
    of::Dict{Value,Int}
end

# (`replaced` maps values to the ones that are going to replace them)
ValueNumbers(domtree::DomTree, datalayout; strict::Bool, replaced=Dict{Value,Value}(),
             numbers=Dict{Any,Int}()) =
    ValueNumbers(strict, domtree, LinearForms(datalayout; exact=true, replaced), numbers, Dict())

function value_number(n::ValueNumbers, v::Value)
    v = replacement(n.forms, v)
    haskey(n.of, v) && return n.of[v]
    key = value_key(n, v)
    return n.of[v] = get!(() -> length(n.numbers) + 1, n.numbers, key)
end

function value_key(n::ValueNumbers, v::Value)
    # (back-ends merge equal operations with different fast-math flags)
    operation() = operation_key(v, [value_number(n, operand) for operand in operands_of(v)];
                                with_flags=n.strict)
    n.strict && return is_pure(v) ? operation() : v
    if int_width(v) in (32, 64)
        form = linear_form(n.forms, v)
        is_leaf(form) || return form_key(int_width(v), number_leaves(n, form))
    elseif v isa LLVM.GetElementPtrInst
        traced = trace_pointer(n.forms, v)
        traced === nothing ||
            return (:address, value_number(n, traced[1]), number_leaves(n, traced[2]))
    end
    v isa LLVM.PHIInst && return phi_key(n, v)
    return is_pure(v) || v isa LLVM.LoadInst ? operation() : v
end

number_leaves(n::ValueNumbers, form::LinearForm) =
    numbered_terms(n.forms, form, leaf -> value_number(n, leaf))

# Phis start from the same value and, if they are counters, take the same steps.
function phi_key(n::ValueNumbers, phi::LLVM.PHIInst)
    start = Set{Tuple{LLVM.BasicBlock,Int}}()
    steps = Set{Union{Int64,Nothing}}()
    for (value, bb) in phi.incoming
        if !dominates(n.domtree, phi.parent, bb)
            push!(start, (bb, value_number(n, value)))
        elseif int_width(phi) in (32, 64)
            step = linear_form(n.forms, value) + Int64(-1) * linear_form(n.forms, phi)
            push!(steps, isempty(variable_terms(step)) ? constant_term(step) : nothing)
        end
    end
    return (:phi, phi.parent, string(phi.value_type), start, steps)
end

uses_integers(inst::LLVM.Instruction) = any(inst.operands) do v
    !(v isa LLVM.Constant) && (int_width(v) > 1 || v.value_type isa LLVM.PointerType)
end

# The instructions that turn integers or addresses into anything else, for which it matters
# whether two of them do the same
observers(f::LLVM.Function) =
    [inst for bb in f.blocks for inst in bb.instructions
     if uses_integers(inst) && (inst isa Union{LLVM.LoadInst,LLVM.StoreInst,LLVM.ICmpInst} ||
                                inst.value_type isa Union{LLVM.FloatingPointType,LLVM.VectorType})]

observed_number(n::ValueNumbers, inst::LLVM.Instruction) =
    value_number(n, inst isa Union{LLVM.LoadInst,LLVM.StoreInst} ? inst.pointer_operand : inst)

# Could a back-end find any of these instructions to do the same after replacing values, if it
# couldn't before?
function makes_equal(observers, domtree::DomTree, datalayout, replaced::Dict{Value,Value})
    before = ValueNumbers(domtree, datalayout; strict=true)
    after = ValueNumbers(domtree, datalayout; strict=true, replaced, before.numbers)
    possible = ValueNumbers(domtree, datalayout; strict=false, replaced)
    equal = Dict{Int,Vector{LLVM.Instruction}}()
    for inst in observers
        push!(get!(Vector{LLVM.Instruction}, equal, observed_number(possible, inst)), inst)
    end
    return any(values(equal)) do insts
        numbers = [observed_number(before, inst) for inst in insts]
        !allequal(numbers) && numbers != [observed_number(after, inst) for inst in insts]
    end
end
