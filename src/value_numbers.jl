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

# the key of an operation on operands with these numbers
function operation_key(inst::LLVM.Instruction, operands::Vector{Int}; with_flags::Bool=true)
    is_comparison = inst isa Union{LLVM.ICmpInst,LLVM.FCmpInst}
    details = is_comparison ? inst.predicate :
              inst isa LLVM.CallInst ? intrinsic_name(inst) :
              inst isa Union{LLVM.ExtractValueInst,LLVM.InsertValueInst} ? collect(inst.indices) :
              inst isa LLVM.GetElementPtrInst ? string(inst.source_element_type) : nothing
    if is_comparison && operands[1] > operands[2]
        details = LLVM.swapped_predicate(inst.predicate)
        operands = reverse(operands)
    elseif is_commutative(inst)
        operands = [sort(operands[1:2]); operands[3:end]]
    end
    flags = with_flags && LLVM.supports_fast_math(inst) ? NamedTuple(inst.fast_math) : nothing
    return (inst.opcode, string(inst.value_type), details, flags, operands)
end

is_commutative(::LLVM.Instruction) = false
is_commutative(::Union{LLVM.FAddInst,LLVM.FMulInst,LLVM.AddInst,LLVM.MulInst,LLVM.AndInst,
                       LLVM.OrInst,LLVM.XorInst}) = true
is_commutative(inst::LLVM.CallInst) = startswith(intrinsic_name(inst), r"llvm\.(fma|fmuladd)\.")

function is_leaf(form::LinearForm)
    length(form.terms) == 1 || return false
    product, c = only(form.terms)
    return length(product) == 1 && c == 1
end

form_key(width::Int, terms) = (:integer, width, sort!([p => c for (p, c) in terms if c != 0]))

# the terms of a form, with the numbers of its leaves
function number_leaves(n::ValueNumbers, form::LinearForm)
    terms = Dict{Vector{Int},Int64}()
    for (product, c) in form.terms
        numbers = sort!([value_number(n, n.forms.leaves[leaf]) for leaf in product])
        terms[numbers] = get(terms, numbers, Int64(0)) + c
    end
    return terms
end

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
