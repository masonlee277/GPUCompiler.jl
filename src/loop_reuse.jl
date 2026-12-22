# values that the next iteration of a loop needs again
#
# A loop over the levels of a column that reads a stencil, or takes the difference of a flux at
# two faces, computes much of what it needs at level `k + 1` twice: in iteration `k`, and in the
# next one. This pass finds instructions that will have the value in the next iteration that
# another instruction has in this one, and carries that value over in a phi instead, which costs
# a register. What the first iteration needs is computed before the loop.
#
# Values are compared by numbering them: two instructions get the same number if they apply the
# same operation to operands with the same number. The number an instruction has in the next
# iteration follows from what its operands are then: a phi in the loop header has the value that
# the latch passes to it. Integers and addresses are compared as linear forms (`LinearForm`).

struct MemoryAccess
    inst::LLVM.Instruction
    base::Value
    offset::LinearForm      # in bytes
    bytes::Int
end

struct LoopReuse
    f::LLVM.Function
    loop::LLVM.Analysis.Loop
    domtree::DomTree
    forms::LinearForms
    # the alias class of a pointer, or `nothing`
    alias_class::Any
    # whether the back-end fuses all products, or only the ones that are marked with `contract`
    contracts::Bool
    # loads of what the same iteration has already, but that have to stay
    repeated::Set{Value}
    accesses::Vector{MemoryAccess}
    access_of::Dict{LLVM.Instruction,MemoryAccess}
    numbers::Dict{Any,Int}
    values::Dict{Int,Value}         # a value with this number, if known when the iteration ends
    current::Dict{Value,Int}
    next::Dict{Value,Union{Int,Nothing}}
end

function LoopReuse(f::LLVM.Function, loop, domtree::DomTree, alias_class, contracts::Bool,
                   repeated=Set{Value}())
    forms = LinearForms(f.parent.datalayout; exact=true)
    accesses = memory_accesses(forms, loop, f)
    accesses === nothing && return nothing
    return LoopReuse(f, loop, domtree, forms, alias_class, contracts, repeated, accesses,
                     Dict(x.inst => x for x in accesses), Dict(), Dict(), Dict(), Dict())
end

header_phi(r::LoopReuse, v) = v isa LLVM.PHIInst && v.parent == r.loop.header
from(phi::LLVM.PHIInst, block) = only(value for (value, bb) in phi.incoming if bb == block)
in_loop(r::LoopReuse, v) = v isa LLVM.Instruction && v.parent in r.loop


## numbering

const PURE_INTRINSICS = ("llvm.fma.", "llvm.fmuladd.", "llvm.fabs.", "llvm.sqrt.", "llvm.copysign.",
                         "llvm.minnum.", "llvm.maxnum.", "llvm.minimum.", "llvm.maximum.",
                         "llvm.smin.", "llvm.smax.", "llvm.umin.", "llvm.umax.",
                         "llvm.nvvm.rcp.", "llvm.nvvm.fmin.", "llvm.nvvm.fmax.",
                         "llvm.nvvm.sqrt.", "llvm.nvvm.div.", "llvm.nvvm.fabs.")

const FreeCast = Union{LLVM.TruncInst,LLVM.ZExtInst,LLVM.SExtInst,LLVM.BitCastInst}
# (integer divisions could trap when they are computed before the loop)
const PureInst = Union{FreeCast,LLVM.FNegInst,LLVM.FAddInst,LLVM.FSubInst,LLVM.FMulInst,
                       LLVM.FDivInst,LLVM.AddInst,LLVM.SubInst,LLVM.MulInst,LLVM.ShlInst,LLVM.LShrInst,
                       LLVM.AShrInst,LLVM.AndInst,LLVM.OrInst,LLVM.XorInst,LLVM.ICmpInst,
                       LLVM.FCmpInst,LLVM.SelectInst,LLVM.FPTruncInst,LLVM.FPExtInst,
                       LLVM.SIToFPInst,LLVM.UIToFPInst,LLVM.FPToSIInst,LLVM.FPToUIInst,
                       LLVM.ExtractValueInst,LLVM.InsertValueInst,LLVM.ExtractElementInst,
                       LLVM.InsertElementInst,LLVM.GetElementPtrInst}

is_pure(::Value) = false
is_pure(::PureInst) = true
is_pure(inst::LLVM.CallInst) =
    any(prefix -> startswith(intrinsic_name(inst), prefix), PURE_INTRINSICS)

number!(r::LoopReuse, key) = get!(() -> length(r.numbers) + 1, r.numbers, key)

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

operands_of(inst::LLVM.CallInst) = collect(inst.arguments)
operands_of(inst::LLVM.Instruction) = collect(inst.operands)

# integers that are sums or products have the number of their linear form, if it is exact
function exact_form(r::LoopReuse, v::Value)
    int_width(v) in (32, 64) || return nothing
    form = linear_form(r.forms, v)
    return form.modulus >= int_width(v) && !is_leaf(form) ? form : nothing
end
function is_leaf(form::LinearForm)
    length(form.terms) == 1 || return false
    product, c = only(form.terms)
    return length(product) == 1 && c == 1
end

form_key(width::Int, terms) = (:integer, width, sort!([p => c for (p, c) in terms if c != 0]))

# the number that a value has in this iteration
function current_number(r::LoopReuse, v::Value)
    haskey(r.current, v) && return r.current[v]
    key = v
    if in_loop(r, v) && !(v isa LLVM.PHIInst)
        form = exact_form(r, v)
        if form !== nothing
            key = form_key(int_width(v), numbered_terms(r.forms, form, leaf -> current_number(r, leaf)))
        elseif is_pure(v)
            key = operation_key(v, [current_number(r, operand) for operand in operands_of(v)])
        end
    end
    number = number!(r, key)
    return r.current[v] = number
end

# replace the leaves of a form by the numbers `number(leaf)`, or return `nothing` if one has none
function numbered_terms(forms::LinearForms, form::LinearForm, number)
    terms = Dict{Vector{Int},Int64}()
    for (product, c) in form.terms
        numbers = Int[]
        for leaf in product
            n = number(forms.leaves[leaf])
            n === nothing && return nothing
            push!(numbers, n)
        end
        sort!(numbers)
        terms[numbers] = get(terms, numbers, Int64(0)) + c
    end
    return terms
end

# the form that an integer has in the next iteration: that of what the phis become
function next_form(r::LoopReuse, form::LinearForm)
    total = LinearForm(Dict{Vector{Int},Int64}(), form.modulus)
    for (product, c) in form.terms
        term = LinearForm(c)
        for leaf in product
            v = r.forms.leaves[leaf]
            next = if header_phi(r, v)
                linear_form(r.forms, from(v, r.loop.latch))
            elseif !in_loop(r, v)
                LinearForm(Dict([leaf] => Int64(1)), 64)
            else
                x = next_value(r, v)
                x === nothing && return nothing
                linear_form(r.forms, x)
            end
            next.modulus >= int_width(v) || return nothing
            # (extended leaves of 32 bits are only known modulo 2^32)
            term *= LinearForm(next.terms, 64)
        end
        total += term
    end
    return total
end

# the number that a value will have in the next iteration, if a value has it in this one
function next_number(r::LoopReuse, v::Value)
    haskey(r.next, v) && return r.next[v]
    r.next[v] = nothing
    number = if !in_loop(r, v)
        current_number(r, v)
    elseif header_phi(r, v)
        current_number(r, from(v, r.loop.latch))
    elseif haskey(r.access_of, v) && v isa LLVM.LoadInst
        x = available_value(r, r.access_of[v]; shift=true)
        x === nothing ? nothing : current_number(r, x)
    elseif exact_form(r, v) !== nothing
        form = next_form(r, exact_form(r, v))
        terms = form === nothing ? nothing :
                numbered_terms(r.forms, form, leaf -> current_number(r, leaf))
        terms === nothing ? nothing : get(r.numbers, form_key(int_width(v), terms), nothing)
    elseif is_pure(v)
        operands = [next_number(r, operand) for operand in operands_of(v)]
        any(isnothing, operands) ? nothing :
            get(r.numbers, operation_key(v, convert(Vector{Int}, operands)), nothing)
    end
    return r.next[v] = number
end

# the value in this iteration that `v` will have in the next one
function next_value(r::LoopReuse, v::Value)
    number = next_number(r, v)
    return number === nothing ? nothing : get(r.values, number, nothing)
end


## memory

access_type(inst::LLVM.LoadInst) = inst.value_type
access_type(inst::LLVM.StoreInst) = inst.operands[1].value_type

# the offset of an access in the next iteration, unless its base changes as well
next_offset(r::LoopReuse, access::MemoryAccess) =
    in_loop(r, access.base) ? nothing : next_form(r, access.offset)

strictly_before(r::LoopReuse, a::LLVM.Instruction, b::LLVM.Instruction) =
    a != b && dominates(r.domtree, a, b)

# Can the two accesses overlap, where `a` is made in the next iteration if `shift`?
function may_overlap(r::LoopReuse, a::MemoryAccess, b::MemoryAccess; shift::Bool=false)
    if a.base != b.base
        x, y = r.alias_class(a.base), r.alias_class(b.base)
        return x === nothing || y === nothing || x == y
    end
    offset = shift ? next_offset(r, a) : a.offset
    offset === nothing && return true
    distance = offset + Int64(-1) * b.offset
    isempty(variable_terms(distance)) && distance.modulus == 64 || return true
    return -a.bytes < constant_term(distance) < b.bytes
end

function same_address(r::LoopReuse, a::MemoryAccess, b::MemoryAccess; shift::Bool)
    a.base == b.base && access_type(a.inst) == access_type(b.inst) || return false
    offset = shift ? next_offset(r, a) : a.offset
    return offset !== nothing && offset.modulus == 64 && b.offset.modulus == 64 &&
           offset.terms == b.offset.terms
end

# What a load will read in the next iteration if `shift`, or otherwise in this one, if that has
# been loaded or stored in this iteration already and nothing overwrites it in between.
function available_value(r::LoopReuse, load::MemoryAccess; shift::Bool)
    found = nothing
    for x in r.accesses
        shift ? dominates(r.domtree, x.inst.parent, r.loop.latch) :
                strictly_before(r, x.inst, load.inst) || continue
        same_address(r, load, x; shift) || continue
        (found === nothing || strictly_before(r, found.inst, x.inst)) && (found = x)
    end
    found === nothing && return nothing
    for store in r.accesses
        store.inst isa LLVM.StoreInst || continue
        after_found = store.inst != found.inst && !strictly_before(r, store.inst, found.inst)
        before_load = !strictly_before(r, load.inst, store.inst)
        if shift
            # stored in this iteration, after the value was loaded or stored
            after_found && may_overlap(r, store, found) && return nothing
            # stored in the next iteration, before the load (which reads the same location then),
            # or in the first iteration, for which it is loaded before the loop
            before_load && (may_overlap(r, store, found; shift=true) ||
                            may_overlap(r, store, load)) && return nothing
        else
            after_found && before_load && may_overlap(r, store, found) && return nothing
        end
    end
    return found.inst isa LLVM.StoreInst ? found.inst.operands[1] : found.inst
end

# Would two instructions do the same if everything that uses `v` used `x` instead?
function merges_uses(v::Value, x::Value)
    same(a, b) = a == b || a == v && b == x
    return any(Iterators.product(users(v), users(x))) do (a, b)
        a != b && is_pure(a) && is_pure(b) && a.opcode == b.opcode || return false
        p, q = operands_of(a), operands_of(b)
        return length(p) == length(q) &&
               (all(same.(p, q)) || is_commutative(a) && all(same.(p[[2; 1; 3:end]], q)))
    end
end

# Could the back-end fuse other products if everything that uses `load` used `value` instead?
affects_fusing(r::LoopReuse, load::LLVM.LoadInst, value::Value) =
    is_product(r, without_sign(value)) && (summed(without_sign(value)) || summed(load)) ||
    merges_uses(load, value)

# Remove loads of what the same iteration has loaded or stored already. LLVM only finds those for
# which it can tell that the addresses are the same. The ones that have to stay are kept in
# `r.repeated`.
function remove_repeated_loads!(r::LoopReuse)
    count = 0
    for access in copy(r.accesses)
        access.inst isa LLVM.LoadInst || continue
        value = available_value(r, access; shift=false)
        value === nothing && continue
        if affects_fusing(r, access.inst, value)
            push!(r.repeated, access.inst)
            continue
        end
        replace_uses!(access.inst, value)
        filter!(!=(access), r.accesses)
        LLVM.erase!(access.inst)
        count += 1
    end
    return count
end

# all loads and stores in the loop, or `nothing` if it does anything else with global memory
function memory_accesses(forms::LinearForms, loop, f::LLVM.Function)
    accesses = MemoryAccess[]
    for bb in f.blocks
        bb in loop || continue
        for inst in bb.instructions
            orders_memory(inst) && return nothing
            if inst isa LLVM.LoadInst || inst isa LLVM.StoreInst
                inst.volatile && return nothing
                traced = trace_pointer(forms, inst.pointer_operand)
                bytes = Int(LLVM.abi_size(forms.datalayout, access_type(inst)))
                if traced === nothing
                    traced = (inst.pointer_operand, LinearForm(Int64(0)))
                end
                push!(accesses, MemoryAccess(inst, traced..., bytes))
            elseif inst isa LLVM.CallBase
                effects = LLVM.effective_memory_effects(inst) & _argument_memory_mask()
                effects.access === :none || return nothing
            elseif inst isa Union{LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}
                return nothing
            end
        end
    end
    return accesses
end


## transformation

# Would the first iteration execute this instruction in any case?
runs_first(r::LoopReuse, inst::LLVM.Instruction) =
    inst.parent == r.loop.header ||
    dominates(r.domtree, inst.parent, r.loop.latch) && all(r.f.blocks) do bb
        !(bb in r.loop) || bb == r.loop.latch || all(in(r.loop), bb.terminator.successors)
    end

# Compute the value that `v` has in the first iteration before the loop.
function first_value!(r::LoopReuse, clones::Dict{Value,Value}, v::Value)
    in_loop(r, v) || return v
    header_phi(r, v) && return from(v, r.loop.preheader)
    return get!(clones, v) do
        operands = [first_value!(r, clones, operand) for operand in v.operands]
        clone = move!(copy(v), LLVM.before(r.loop.preheader.terminator))
        foreach(n -> clone.operands[n] = operands[n], eachindex(operands))
        clone
    end
end

# Can `v` be computed before the loop, without any of the values in `except`?
function is_clonable(r::LoopReuse, v::Value, except::Set{Value}, seen=Set{Value}())
    in_loop(r, v) && !header_phi(r, v) && !(v in seen) || return true
    push!(seen, v)
    v in except && return false
    is_pure(v) || v isa LLVM.LoadInst && runs_first(r, v) || return false
    return all(operand -> is_clonable(r, operand, except, seen), operands_of(v))
end

# What it takes to compute a value again, where a load counts for its address as well
cost(::LLVM.Instruction) = 1
cost(::LLVM.LoadInst) = 6
cost(::Union{LLVM.FDivInst,LLVM.CallInst}) = 4

# The back-end fuses products with the sums that use them, but not always: this can depend on
# everything that uses a product, and on the other operand of a sum. The bits of such a sum
# aren't known here, so two sums that look the same can differ. To get the same results as without
# this pass, only carry over what can't depend on that, and leave the uses of products alone.
is_product(r::LoopReuse, v) = v isa LLVM.FMulInst && (r.contracts || v.fast_math.contract)
is_sum(v) = v isa Union{LLVM.FAddInst,LLVM.FSubInst}
users(v::Value) = [use.user for use in v.uses]
without_sign(v::Value) = v isa LLVM.FNegInst ? v.operands[1] : v
summed(v::Value) = any(user -> is_sum(user) || user isa LLVM.FNegInst && summed(user), users(v))

# Can the bits of `v` depend on what the back-end fuses?
function is_ambiguous(r::LoopReuse, v::Value, seen=Set{Value}())
    in_loop(r, v) && !(v isa Union{LLVM.PHIInst,LLVM.LoadInst}) && !(v in seen) || return false
    push!(seen, v)
    is_sum(v) && any(x -> is_product(r, without_sign(x)), operands_of(v)) && return true
    return any(operand -> is_ambiguous(r, operand, seen), operands_of(v))
end

can_fuse(r::LoopReuse, v::Value) = is_product(r, without_sign(v)) && summed(without_sign(v))

# Will `v` have the bits in the next iteration that `x` has in this one, and does `x` keep them
# if it gets another user? (What is loaded has the bits that were stored in any case.)
is_exact(r::LoopReuse, v::Value, x::Value) =
    !can_fuse(r, v) && !can_fuse(r, x) &&
    (v isa LLVM.LoadInst || !is_ambiguous(r, v) && !is_ambiguous(r, x))

# what uses a product, each with the changes of sign in between
uses_of_product(v::Value) = reduce(vcat, map(users(v)) do user
    user isa LLVM.FNegInst ? [[user; rest] for rest in uses_of_product(user)] : [Value[user]]
end; init=Vector{Value}[])

# The products in the loop that a sum outside of it uses as well, with the values that the first
# iteration computes them from. (The back-end may not fuse that one if it is computed for the first
# iteration, too.)
function repeated_products(r::LoopReuse)
    first_values = Dict{Value,Value}(phi => from(phi, r.loop.preheader)
                                     for phi in r.loop.header.instructions if phi isa LLVM.PHIInst)
    n = ValueNumbers(r.domtree, r.forms.datalayout; strict=false, replaced=first_values)
    products = [inst for bb in r.f.blocks for inst in bb.instructions if is_product(r, inst)]
    outside = Set(value_number(n, x) for x in products if !in_loop(r, x) && summed(x))
    return Set{Value}(x for x in products if in_loop(r, x) && value_number(n, x) in outside)
end

# Remove values from `known` until every product keeps either all or none of its users.
function keep_fused!(r::LoopReuse, known::Set{LLVM.Instruction})
    products = [inst for bb in r.f.blocks if bb in r.loop
                for inst in bb.instructions if is_product(r, inst) && summed(inst)]
    changed = true
    while changed
        changed = false
        for product in products
            uses = uses_of_product(product)
            0 < count(use -> any(in(known), use), uses) < length(uses) || continue
            foreach(use -> setdiff!(known, use), uses)
            changed = true
        end
    end
    return known
end

# Choose what to carry in at most `limit` registers. Of the values that are available for the next
# iteration, these are the ones that something uses which isn't available itself.
function carried_values(r::LoopReuse, limit::Int)
    order = LLVM.Instruction[]
    products = repeated_products(r)
    # what the phis in the header, or the ones that are going to be, get from this iteration
    phis = Pair{Value,Value}[phi => from(phi, r.loop.latch) for phi in r.loop.header.instructions
                             if phi isa LLVM.PHIInst]
    for bb in r.f.blocks, inst in bb.instructions
        bb in r.loop && !header_phi(r, inst) && !(inst in r.repeated) || continue
        x = next_value(r, inst)
        x !== nothing && x != inst && in_loop(r, x) && is_clonable(r, inst, products) &&
            is_exact(r, inst, x) || continue
        # (two phis with the same values can turn out to be one)
        any(((phi, value),) -> value == x && merges_uses(inst, phi), phis) && continue
        push!(order, inst)
        push!(phis, inst => x)
    end
    known = Set{LLVM.Instruction}(order)
    registers(values) = sum(v -> words(v.value_type), values; init=0)
    function carried()
        while true
            keep_fused!(r, known)
            values = filter(v -> v in known && any(use -> !(use.user in known), v.uses), order)
            # indices and addresses are cheap, and predicates are scarce
            others = filter(v -> words(v.value_type) == 0, values)
            isempty(others) && return values
            setdiff!(known, others)
        end
    end

    # compute cheap operations again if that takes fewer registers, because what they are
    # applied to is needed anyway or is the same for several of them
    repeated = true
    while repeated
        repeated = false
        values = carried()
        cheap = filter(v -> cost(v) == 1, values)
        needed = [filter(in(known), operands_of(v)) for v in cheap]
        for operands in needed
            results = cheap[[issubset(others, operands) for others in needed]]
            registers(setdiff(operands, values)) < registers(results) || continue
            setdiff!(known, results)
            repeated = true
            break
        end
    end

    # with too few registers for all of them, give up what is cheapest to compute
    while (values = carried(); registers(values) > limit)
        delete!(known, argmin(cost, values))
    end
    return values
end

function reuse_across_iterations!(r::LoopReuse, builder::IRBuilder, limit::Int)
    carried = carried_values(r, limit)
    clones = Dict{Value,Value}()
    phis = map(carried) do v
        start = first_value!(r, clones, v)
        position!(builder, LLVM.before(first(r.loop.header.instructions)))
        phi = phi!(builder, v.value_type)
        push!(phi.incoming, (start, r.loop.preheader))
        push!(phi.incoming, (next_value(r, v), r.loop.latch))
        phi
    end
    # (the value that one phi gets from the latch can be another one that is carried)
    foreach(replace_uses!, carried, phis)
    return length(carried)
end

# An estimate of how many 32-bit registers a loop needs: those for the floating-point numbers that
# are live at once, and an address for every array. (The indices aren't counted, as these change
# most between here and the machine code.)
function register_pressure(r::LoopReuse)
    is_counted(v) = v isa LLVM.Instruction && words(v.value_type) > 0
    live_in = Dict(bb => Set{Value}() for bb in r.f.blocks)
    highest = 0
    changed = true
    while changed
        changed = false
        highest = 0
        for bb in reverse(collect(r.f.blocks))
            live = Set{Value}()
            for succ in bb.terminator.successors
                union!(live, live_in[succ])
                for inst in succ.instructions
                    inst isa LLVM.PHIInst || break
                    is_counted(from(inst, bb)) && push!(live, from(inst, bb))
                end
            end
            count = sum(v -> words(v.value_type), live; init=0)
            most = count
            for inst in reverse(collect(bb.instructions))
                inst in live && (delete!(live, inst); count -= words(inst.value_type))
                inst isa LLVM.PHIInst && continue
                for operand in inst.operands
                    is_counted(operand) && !(operand in live) || continue
                    push!(live, operand)
                    count += words(operand.value_type)
                end
                most = max(most, count)
            end
            bb in r.loop && (highest = max(highest, most))
            changed |= live != live_in[bb]
            live_in[bb] = live
        end
    end
    return highest + 2 * length(unique(access.base for access in r.accesses))
end

words(::LLVMType) = 0
words(T::LLVM.FloatingPointType) = T isa LLVM.DoubleType ? 2 : 1
words(T::LLVM.VectorType) = Int(T.length) * words(T.element_type)


## pass

# aim for at most 64 registers, some of which hold what the back-end adds
const REUSE_REGISTER_LIMIT = 56

function reuse_loop_values!(@nospecialize(job::CompilerJob), f::LLVM.Function,
                            am::LLVM.FunctionAnalysisManager)
    args = classify_arguments(job, f.function_type; post_optimization=true)
    params = Dict{LLVM.Argument,Int}(f.parameters[arg.idx] => arg.idx
                                     for arg in args if arg.idx !== nothing)
    first_arg = kernel_state_type(job) === Nothing ? 0 : 1
    classes = Dict{Tuple{Int,Int},Int}()
    for (arg, offset, class) in something(kernel_argument_alias_classes(job), ())
        idx = args[arg + first_arg].idx
        idx === nothing || (classes[(idx, offset)] = class)
    end
    origins = ArgumentOrigins(f.parent.datalayout, params, Dict{LLVM.Value,Any}())
    function alias_class(ptr)
        origin = ptr isa LLVM.Argument ? aggregate_origin(origins, ptr) : pointer_origin(origins, ptr)
        return origin isa Tuple ? get(classes, origin, nothing) : nothing
    end

    contracts = contracts_products(job.config.target)
    count = 0
    @dispose builder=IRBuilder() begin
        loops = am[LoopInfo]
        innermost = unique(loop for loop in (loops[bb] for bb in f.blocks)
                           if loop !== nothing && isempty(loop.subloops))
        for loop in innermost
            (loop.latch === nothing || loop.preheader === nothing) && continue
            r = LoopReuse(f, loop, am[DomTree], alias_class, contracts)
            r === nothing && continue
            removed = remove_repeated_loads!(r)
            if removed > 0
                # what was found so far can refer to the loads that are gone
                r = LoopReuse(f, loop, am[DomTree], alias_class, contracts, r.repeated)
                count += removed
            end
            for bb in f.blocks
                bb in loop && dominates(r.domtree, bb, loop.latch) || continue
                for inst in bb.instructions
                    get!(r.values, current_number(r, inst), inst)
                end
            end
            room = REUSE_REGISTER_LIMIT - register_pressure(r)
            room > 0 && (count += reuse_across_iterations!(r, builder, room))
        end
    end
    return count > 0
end

function ReuseLoopValuesPass(@nospecialize(job::CompilerJob), entry::String)
    function reuse!(f, am)
        changed = f.name == entry && reuse_loop_values!(job, f, am)
        return changed ? PreservedAnalyses(CFGAnalyses) : PreservedAnalyses(AllAnalyses)
    end
    return FunctionPass("GPUReuseLoopValues", reuse!; analyses=true)
end

function reuse_loop_values!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry)
    entry isa String && job.config.kernel && reuses_loop_values(job.config.target) &&
        !launches_itself(mod, entry) || return
    @dispose pb=PassBuilder() begin
        pass = ReuseLoopValuesPass(job, entry)
        register!(pb, pass)
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, pass)
            add!(fpm, ADCEPass())
        end
        run!(pb, mod)
    end
    return
end
