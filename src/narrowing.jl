# 32-bit offsets into the arrays a kernel is called with
#
# Array indices are 64-bit integers, which GPUs add in two instructions and keep in two
# registers. The caller of a kernel knows how large its arrays are, though: when every access
# through a pointer argument stays within 2^bits bytes of that pointer
# (`kernel_argument_reach`), the low bits of its offset determine all of it, so it can be
# computed with 32-bit arithmetic that is allowed to wrap.
#
# The pass writes every such offset as a sum of products of leaves, where a leaf is a value
# that is not itself a sum or product. Accesses that differ only in the constant term, or in
# the array they index, then share one 32-bit index. The constants become immediate offsets
# of the loads and stores; as those are added to the final 64-bit address, it doesn't matter
# whether the index computations they came from could wrap.

using LLVM.Analysis: ConstantRange, KnownBits, LoopInfo, ScalarEvolution, SCEVAddRecExpr,
                     SCEVConstant, is_loop_invariant, step_recurrence

# A sum of products that equals the value it stands for modulo `2^modulus`. Maps products,
# which are sorted lists of leaf numbers, to their coefficients. The empty product is the
# constant term.
struct LinearForm
    terms::Dict{Vector{Int},Int64}
    modulus::Int

    LinearForm(terms, modulus) = new(filter!(term -> term.second != 0, terms), modulus)
end

LinearForm(constant::Int64) = LinearForm(Dict(Int[] => constant), 64)

constant_term(form::LinearForm) = get(form.terms, Int[], Int64(0))
variable_terms(form::LinearForm) = filter(term -> !isempty(term.first), form.terms)

Base.:+(a::LinearForm, b::LinearForm) =
    LinearForm(mergewith(+, a.terms, b.terms), min(a.modulus, b.modulus))

# scaling a value by a power of two also scales what is known about it
Base.:*(scale::Int64, a::LinearForm) =
    LinearForm(Dict(product => scale * c for (product, c) in a.terms),
               min(64, a.modulus + trailing_zeros(scale)))

function Base.:*(a::LinearForm, b::LinearForm)
    isempty(variable_terms(a)) && a.modulus == 64 && return constant_term(a) * b
    isempty(variable_terms(b)) && b.modulus == 64 && return constant_term(b) * a
    terms = Dict{Vector{Int},Int64}()
    for (x, c) in a.terms, (y, d) in b.terms
        product = sort!([x; y])
        terms[product] = get(terms, product, 0) + c * d
    end
    return LinearForm(terms, min(a.modulus, b.modulus))
end

# The values in a function, written as sums of products of leaves
struct LinearForms
    datalayout::LLVM.DataLayout
    leaves::Vector{Value}
    leaf_numbers::Dict{Value,Int}
    forms::Dict{Value,LinearForm}
    # 32-bit sums that were extended to 64 bits
    sums::Vector{Pair{Value,LinearForm}}
    # whether conversions are leaves, so that forms aren't just known modulo 2^32
    exact::Bool
    # values to look at instead of others
    replaced::Dict{Value,Value}
end
LinearForms(datalayout; exact=false, replaced=Dict{Value,Value}()) =
    LinearForms(datalayout, Value[], Dict(), Dict(), [], exact, replaced)

function replacement(n::LinearForms, v::Value)
    while haskey(n.replaced, v)
        v = n.replaced[v]
    end
    return v
end

struct ArgumentAccess
    inst::LLVM.Instruction
    pointer::Value          # the pointer argument
    offset::LinearForm      # in bytes
    reach::Int              # in bits
end

struct OffsetNarrower
    f::LLVM.Function
    target::AbstractCompilerTarget
    addressing::OffsetAddressing
    origins::ArgumentOrigins
    reach::Dict{Tuple{Int,Int},Int}
    domtree::DomTree
    loops::LoopInfo
    scev::ScalarEvolution
    builder::IRBuilder
    forms::LinearForms
    narrow_leaves::Dict{Value,Value}
    # the number of every access in its block
    positions::Dict{LLVM.Instruction,Int}
end


## analysis

int_width(v::Value) = v.value_type isa LLVM.IntegerType ? Int(v.value_type.width) : 0

function linear_form(n::LinearForms, v::Value)
    v = replacement(n, v)
    v isa ConstantInt && return LinearForm(convert(Int64, v))
    haskey(n.forms, v) && return n.forms[v]
    form = sum_of_products(n, v)
    # a sum of many products is cheaper to compute the way it was written
    if form === nothing || length(form.terms) > 12 ||
       any(term -> length(term.first) > 4, form.terms)
        leaf = get!(n.leaf_numbers, v) do
            push!(n.leaves, v)
            length(n.leaves)
        end
        form = LinearForm(Dict([leaf] => Int64(1)), 64)
    end
    return n.forms[v] = LinearForm(form.terms, min(form.modulus, int_width(v)))
end

function sum_of_products(n::LinearForms, v::Value)
    if v isa LLVM.ZExtInst || v isa LLVM.SExtInst
        x = v.operands[1]
        int_width(x) == 32 && !n.exact || return nothing
        form = linear_form(n, x)
        length(variable_terms(form)) > 1 && push!(n.sums, x => form)
        return form
    elseif v isa LLVM.TruncInst
        int_width(v.operands[1]) == 64 && !n.exact || return nothing
        return linear_form(n, v.operands[1])
    elseif v isa LLVM.AddInst
        return linear_form(n, v.operands[1]) + linear_form(n, v.operands[2])
    elseif v isa LLVM.SubInst
        return linear_form(n, v.operands[1]) + Int64(-1) * linear_form(n, v.operands[2])
    elseif v isa LLVM.MulInst
        return linear_form(n, v.operands[1]) * linear_form(n, v.operands[2])
    elseif v isa LLVM.ShlInst && v.operands[2] isa ConstantInt
        shift = convert(Int64, v.operands[2])
        shift < int_width(v) || return nothing
        return (Int64(1) << shift) * linear_form(n, v.operands[1])
    elseif v isa LLVM.OrInst && v.operands[2] isa ConstantInt
        # LLVM turns an addition that carries nowhere into `or`
        bits = convert(UInt64, v.operands[2])
        bits & ~(KnownBits(v.operands[1]; n.datalayout).zero % UInt64) == 0 || return nothing
        return linear_form(n, v.operands[1]) + linear_form(n, v.operands[2])
    else
        return nothing
    end
end

# the pointer that `ptr` was derived from by indexing, and the offset from it in bytes
function trace_pointer(n::LinearForms, ptr::Value)
    offset = LinearForm(Int64(0))
    while true
        if ptr isa LLVM.GetElementPtrInst
            constant = LLVM.constant_offset(ptr, n.datalayout)
            if constant !== nothing
                offset += LinearForm(Int64(constant))
            else
                length(ptr.indices) == 1 && int_width(ptr.indices[1]) in (32, 64) || return nothing
                size = Int64(LLVM.abi_size(n.datalayout, ptr.source_element_type))
                offset += size * linear_form(n, ptr.indices[1])
            end
            ptr = ptr.pointer_operand
        elseif ptr isa LLVM.BitCastInst
            ptr = ptr.operands[1]
        else
            return ptr, offset
        end
    end
end

# where in the arguments a pointer comes from, if it is used the way it was passed
function argument_origin(n::OffsetNarrower, ptr::Value)
    while ptr isa LLVM.IntToPtrInst || ptr isa LLVM.FreezeInst
        ptr = ptr.operands[1]
    end
    return ptr isa LLVM.LoadInst ? address_origin(n.origins, ptr.pointer_operand) :
           aggregate_origin(n.origins, ptr)
end

pointer_index(::LLVM.Instruction) = nothing
pointer_index(::LLVM.StoreInst) = 2
pointer_index(::Union{LLVM.LoadInst,LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}) = 1

function argument_accesses!(n::OffsetNarrower)
    accesses = ArgumentAccess[]
    for bb in n.f.blocks
        isreachable(n.domtree, bb) || continue
        for (position, inst) in enumerate(bb.instructions)
            operand = pointer_index(inst)
            operand === nothing && continue
            traced = trace_pointer(n.forms, inst.operands[operand])
            traced === nothing && continue
            pointer, offset = traced
            isempty(variable_terms(offset)) && continue
            reach = get(n.reach, argument_origin(n, pointer), nothing)
            reach === nothing && continue
            n.positions[inst] = position
            push!(accesses, ArgumentAccess(inst, pointer, offset, reach))
        end
    end

    # if two accesses go to the same place, but the optimizer couldn't tell, nor should the back-end
    numbers = ValueNumbers(n.domtree, n.forms.datalayout; strict=true)
    written = Dict{Any,Set{Int}}()
    place(access) = (access.pointer, access.offset.terms)
    for access in accesses
        push!(get!(Set{Int}, written, place(access)), observed_number(numbers, access.inst))
    end
    return filter(access -> length(written[place(access)]) == 1, accesses)
end

# Can the sum be shown to be non-negative? The sum of the ranges of the leaves is that of the
# value itself only if it is too small to have wrapped.
function is_nonnegative(n::OffsetNarrower, form::LinearForm, constant::Int64)
    form.modulus >= 34 || return false
    lo = hi = big(constant)
    for (product, c) in variable_terms(form)
        a, b = big(c), big(c)
        for leaf in product
            range = ConstantRange(n.scev, n.scev[n.forms.leaves[leaf]]; signed=true)
            (isempty(range) || range.signed_min < 0) && return false
            a *= range.signed_min
            b *= range.signed_max
        end
        lo += min(a, b)
        hi += max(a, b)
    end
    return lo >= 0 && hi < big(2)^(form.modulus - 1)
end


## placement

# move out of the loops in which neither the leaves nor the pointer change
function hoist(n::OffsetNarrower, at::LLVM.Instruction, leaves, pointer=nothing)
    while true
        loop = n.loops[at.parent]
        loop === nothing && return at
        loop.preheader === nothing && return at
        all(leaf -> is_loop_invariant(loop, n.forms.leaves[leaf]), leaves) || return at
        pointer === nothing || is_loop_invariant(loop, pointer) || return at
        at = loop.preheader.terminator
    end
end

# the last instruction that everything the accesses share can be computed before
function common_position(n::OffsetNarrower, accesses, leaves, pointer=nothing)
    bb = first(accesses).inst.parent
    for access in accesses
        while !dominates(n.domtree, bb, access.inst.parent)
            bb = n.domtree[bb].idom.block
        end
    end
    here = [access.inst for access in accesses if access.inst.parent == bb]
    at = isempty(here) ? bb.terminator : argmin(inst -> n.positions[inst], here)
    return hoist(n, at, leaves, pointer)
end


## emission

const Int32Constant = (x::Int64) -> ConstantInt(LLVM.Int32Type(), x % Int32)
const Int64Constant = (x::Int64) -> ConstantInt(LLVM.Int64Type(), x)

function narrow_leaf!(n::OffsetNarrower, leaf::Int)
    v = n.forms.leaves[leaf]
    int_width(v) == 32 && return v
    return get!(n.narrow_leaves, v) do
        position!(n.builder, v isa LLVM.Instruction ? LLVM.after_def(v) :
                             LLVM.after_phis(n.f.entry))
        trunc!(n.builder, v, LLVM.Int32Type())
    end
end

function emit_scaled!(n::OffsetNarrower, v::Value, by::Int64)
    by == 1 && return v
    ispow2(by) && return shl!(n.builder, v, Int32Constant(Int64(trailing_zeros(by))))
    return mul!(n.builder, v, Int32Constant(by))
end

# the depth of the innermost loop around `at` in which one of the leaves changes
function varying_depth(n::OffsetNarrower, at::LLVM.Instruction, leaves)
    loop = n.loops[hoist(n, at, leaves).parent]
    return loop === nothing ? 0 : loop.depth
end

# Emit a sum of products before `at`, with common factors pulled out. Factors that change in
# inner loops come last, so that the rest is only computed once.
function emit_products!(n::OffsetNarrower, terms, at::LLVM.Instruction)
    place!(leaves) = position!(n.builder, LLVM.before(hoist(n, at, leaves)))
    depth(leaf) = varying_depth(n, at, (leaf,))
    counts = Dict{Int,Int}()
    for product in keys(terms), leaf in unique(product)
        counts[leaf] = get(counts, leaf, 0) + 1
    end
    all_leaves = reduce(vcat, keys(terms))
    if any(>(1), values(counts))
        factor = argmax(leaf -> (counts[leaf] > 1, depth(leaf), counts[leaf], -leaf), keys(counts))
        with = filter(term -> factor in term.first, terms)
        without = filter(term -> !(factor in term.first), terms)
        divided = Dict(deleteat!(copy(product), findfirst(==(factor), product)) => c
                       for (product, c) in with)
        quotient = emit_products!(n, divided, at)
        v = narrow_leaf!(n, factor)
        place!(reduce(vcat, keys(with)))
        total = mul!(n.builder, quotient, v)
        isempty(without) && return total
        rest = emit_products!(n, without, at)
        place!(all_leaves)
        return add!(n.builder, total, rest)
    end
    total = nothing
    for (product, c) in sort!(collect(terms); by=first)
        v = Int32Constant(c)
        factors = sort(product; by=leaf -> (depth(leaf), leaf))
        for (m, leaf) in enumerate(factors)
            x = narrow_leaf!(n, leaf)
            place!(factors[1:m])
            v = m == 1 ? emit_scaled!(n, x, c) : mul!(n.builder, v, x)
        end
        place!(all_leaves)
        total = total === nothing ? v : add!(n.builder, total, v)
    end
    return total
end

# Reuse a sum where it may wrap, unlike where it was written for.
function allow_wrapping!(v::Value)
    v isa Union{LLVM.AddInst,LLVM.SubInst,LLVM.MulInst,LLVM.ShlInst} || return
    v.nsw = false
    v.nuw = false
    foreach(allow_wrapping!, v.operands)
    return
end

# Emit the 32-bit value of a sum of products before `at`. The existing sums it is built from
# may contain constants already, so this returns the constant term it ends up with as well.
function emit_sum!(n::OffsetNarrower, terms::Dict{Vector{Int},Int64}, at::LLVM.Instruction)
    rest = Dict(product => Int64(c % Int32) for (product, c) in terms if c % Int32 != 0)
    constant = Int64(0)
    parts = Pair{Vector{Int},Any}[]     # the leaves of a part, and how to emit it
    for (sum, form) in sort(n.forms.sums; by=sum -> -length(sum.second.terms))
        products = variable_terms(form)
        issubset(keys(products), keys(rest)) || continue
        leaves = reduce(vcat, keys(products))
        sum isa LLVM.Instruction && !dominates(n.domtree, sum, hoist(n, at, leaves)) && continue
        product, c = first(products)
        by, remainder = divrem(rest[product], c)
        remainder == 0 || continue
        all(((product, c),) -> (by * c) % Int32 == rest[product], products) || continue
        foreach(product -> delete!(rest, product), keys(products))
        allow_wrapping!(sum)
        constant += by * constant_term(form)
        push!(parts, leaves => () -> emit_scaled!(n, sum, by))
    end
    # what changes in inner loops is computed separately, and added last
    varying(leaves) = varying_depth(n, at, leaves)
    for d in unique(varying(product) for product in keys(rest))
        part = filter(term -> varying(term.first) == d, rest)
        push!(parts, reduce(vcat, keys(part)) => () -> emit_products!(n, part, at))
    end

    total, leaves = nothing, Int[]
    for (part_leaves, emit!) in sort!(parts; by=part -> varying(part.first))
        position!(n.builder, LLVM.before(hoist(n, at, part_leaves)))
        v = emit!()
        append!(leaves, part_leaves)
        position!(n.builder, LLVM.before(hoist(n, at, leaves)))
        total = total === nothing ? v : add!(n.builder, total, v)
    end
    return something(total, Int32Constant(Int64(0))), constant
end

# The constants to add to an index so that every offset is within reach of an immediate. The
# first one is what the index already contains.
function index_constants(offsets, natural::Int64, limit::Int64, unit::Int)
    constants = [natural]
    for offset in sort!(unique(offsets))
        any(c -> -limit <= offset - c < limit, constants) && continue
        push!(constants, natural + ((offset + limit - 1 - natural) >> unit) << unit)
    end
    return constants
end

# give accesses whose offsets have the same variable terms a common index
function share_index!(n::OffsetNarrower, accesses::Vector{ArgumentAccess};
                      in_bytes::Bool=n.addressing.register_offset)
    (; register_offset, wide_offset, max_immediate) = n.addressing
    reach = maximum(access -> access.reach, accesses)
    form = LinearForm(variable_terms(first(accesses).offset),
                      minimum(access -> access.offset.modulus, accesses))
    leaves = unique!(reduce(vcat, keys(form.terms)))

    # count in the largest unit (of up to 16 bytes) that divides every term
    unit = min(4, minimum(trailing_zeros, values(form.terms)))
    form.modulus >= 32 + unit || (unit = 0)
    form.modulus >= 32 && reach <= 31 + unit || return false

    at = common_position(n, accesses, leaves)
    in_loop = n.loops[at.parent] !== nothing
    if in_loop && register_offset && wide_offset
        step = constant_step(n, form, accesses, at, reach)
        step === nothing || return share_induction!(n, form, accesses, unit, step)
    end

    # or in bytes, if loads and stores can add the offset themselves
    in_bytes &= reach <= 31 || reach == 32 && is_nonnegative(n, form, Int64(0))
    in_bytes && (unit = 0)

    index, constant = emit_sum!(n, Dict(product => c >> unit for (product, c) in form.terms), at)
    constant <<= unit
    constants = index_constants([constant_term(access.offset) for access in accesses],
                                constant, Int64(max_immediate), unit)
    nonnegative = [is_nonnegative(n, form, c) for c in constants]
    in_bytes && reach > 31 && !all(nonnegative) &&
        return share_index!(n, accesses; in_bytes=false)

    remaining = copy(accesses)
    for (c, nonnegative) in zip(constants, nonnegative)
        group = filter(remaining) do access
            -max_immediate <= constant_term(access.offset) - c < max_immediate
        end
        isempty(group) && continue
        setdiff!(remaining, group)

        position!(n.builder, LLVM.before(common_position(n, group, leaves)))
        added = (c - constant) >> unit
        i = added == 0 ? index : add!(n.builder, index, Int32Constant(added))
        # an unsigned offset that may be negative starts 2^31 bytes before the array instead
        bias = in_bytes && !nonnegative && !wide_offset ? Int64(2)^31 : Int64(0)
        bias == 0 || (i = xor!(n.builder, i, Int32Constant(bias)))
        # (in a loop, the back-end steps from one iteration to the next instead)
        in_loop || (i = opaque!(n, i, copy_assembly(n.target, 32)))
        extend! = in_bytes && (nonnegative || bias != 0) ? zext! : sext!
        index_arrays!(n, group, leaves, extend!(n.builder, i, LLVM.Int64Type()), c; unit, bias)
    end
    return true
end

# Rewrite accesses to an address `index * 2^unit - bias` bytes after their array, where the
# index stands for their common variable terms and the constant `c`.
function index_arrays!(n::OffsetNarrower, accesses, leaves, index::Value, c::Int64;
                       unit::Int=0, bias::Int64=Int64(0))
    for pointer in unique(access.pointer for access in accesses)
        own = filter(access -> access.pointer == pointer, accesses)
        position!(n.builder, LLVM.before(common_position(n, own, leaves, pointer)))
        base = bias == 0 ? pointer :
               opaque!(n, index_pointer!(n, pointer, 0, Int64Constant(-bias)),
                       base_copy_assembly(n.target))
        address = index_pointer!(n, base, unit, index)
        for access in own
            position!(n.builder, LLVM.before(access.inst))
            replace_pointer!(n, access, address, constant_term(access.offset) - c)
        end
    end
end

# Do the offsets change by a constant from one iteration of the innermost loop to the next?
# Returns the leaf that changes and the step of the offset.
#
# Two offsets within reach that are known to be a step apart modulo `2^modulus` are exactly that
# far apart if the modulus is large enough. This only holds from one iteration to the next if one
# of the accesses runs in every iteration.
function constant_step(n::OffsetNarrower, form::LinearForm, accesses, at::LLVM.Instruction,
                       reach::Int)
    form.modulus >= reach + 2 || return nothing
    loop = n.loops[at.parent]
    (loop.latch === nothing || loop.preheader === nothing) && return nothing
    any(access -> dominates(n.domtree, access.inst.parent, loop.latch), accesses) || return nothing
    lo, hi = extrema(constant_term(access.offset) for access in accesses)
    hi - lo < n.addressing.max_immediate || return nothing

    varying = filter(keys(form.terms)) do product
        any(leaf -> !is_loop_invariant(loop, n.forms.leaves[leaf]), product)
    end
    length(varying) == 1 && length(only(varying)) == 1 || return nothing
    leaf = only(only(varying))
    phi = n.forms.leaves[leaf]
    phi isa LLVM.PHIInst && phi.parent == loop.header || return nothing
    recurrence = n.scev[phi]
    recurrence isa SCEVAddRecExpr && recurrence.affine || return nothing
    step = step_recurrence(n.scev, recurrence)
    step isa SCEVConstant || return nothing
    bytes = widemul(convert(Int64, step.value), form.terms[[leaf]])
    return abs(bytes) <= Int64(2)^reach ? (leaf, Int64(bytes)) : nothing
end

# Give accesses in a loop a common 64-bit offset that is stepped once per iteration. It starts
# from a 32-bit multiple of `2^unit` bytes.
function share_induction!(n::OffsetNarrower, form::LinearForm, accesses, unit::Int, (leaf, step))
    phi = n.forms.leaves[leaf]
    loop = n.loops[phi.parent]
    entry = loop.preheader.terminator
    first_value = only(value for (value, bb) in phi.incoming if bb == loop.preheader)
    start = form.terms[[leaf]] * linear_form(n.forms, first_value)
    start += LinearForm(filter(term -> term.first != [leaf], form.terms), form.modulus)

    # start from the middle of the constants, so that immediates reach the most iterations
    lo, hi = extrema(constant_term(access.offset) for access in accesses)
    c = (lo + (hi - lo) ÷ 2) >> unit << unit
    terms = Dict(product => c >> unit for (product, c) in variable_terms(start))
    index, constant = emit_sum!(n, terms, entry)
    position!(n.builder, LLVM.before(entry))
    index = add!(n.builder, index, Int32Constant((c + constant_term(start)) >> unit - constant))
    index = sext!(n.builder, index, LLVM.Int64Type())
    index = shl!(n.builder, index, Int64Constant(Int64(unit)))
    position!(n.builder, LLVM.before(first(loop.header.instructions)))
    offset = phi!(n.builder, LLVM.Int64Type())
    position!(n.builder, LLVM.before(loop.latch.terminator))
    next = add!(n.builder, offset, Int64Constant(step))
    append!(offset.incoming, [(index, loop.preheader), (next, loop.latch)])

    position!(n.builder, LLVM.after_phis(loop.header))
    offset_copy = opaque!(n, offset, copy_assembly(n.target, 64))
    index_arrays!(n, accesses, (leaf,), offset_copy, c)
    return true
end

# Hide how a value was computed from the back-end, which would otherwise distribute the
# multiplication by the element size over the sum, or give every array its own induction
# variable. `assembly` is a copy from `copy_assembly` or `base_copy_assembly`.
function opaque!(n::OffsetNarrower, value::Value, assembly)
    assembly === nothing && return value
    T = value.value_type
    ft = LLVM.FunctionType(T, [T])
    call = call!(n.builder, ft, LLVM.InlineAsm(ft, assembly..., false), [value])
    _mark_call_readnone!(call)
    return call
end

# the address `index * 2^unit` bytes after a pointer
function index_pointer!(n::OffsetNarrower, ptr::Value, unit::Int, index::Value)
    T = LLVM.IntType(8 << unit)
    typed = bitcast!(n.builder, ptr, LLVM.PointerType(T, LLVM.addrspace(ptr.value_type)))
    return gep!(n.builder, T, typed, [index])
end

function replace_pointer!(n::OffsetNarrower, access::ArgumentAccess, address::Value,
                          distance::Int64)
    operand = pointer_index(access.inst)
    T = access.inst.operands[operand].value_type
    distance == 0 || (address = index_pointer!(n, address, 0, Int64Constant(distance)))
    access.inst.operands[operand] = bitcast!(n.builder, address, T)
    return
end


## pass

# What the caller of a kernel says about its arguments doesn't hold if the kernel launches itself.
launches_itself(mod::LLVM.Module, entry::String) = !isempty(mod.functions[entry].uses)

function narrow_argument_offsets!(@nospecialize(job::CompilerJob), f::LLVM.Function,
                                  am::LLVM.FunctionAnalysisManager)
    addressing = offset_addressing(job.config.target)
    facts = kernel_argument_reach(job)
    (addressing === nothing || facts === nothing) && return false

    args = classify_arguments(job, f.function_type; post_optimization=true)
    params = Dict{LLVM.Argument,Int}(f.parameters[arg.idx] => arg.idx
                                     for arg in args if arg.idx !== nothing)
    # `classify_arguments` lists the kernel state first
    first_arg = kernel_state_type(job) === Nothing ? 0 : 1
    reach = Dict{Tuple{Int,Int},Int}()
    for (arg, offset, bits) in facts
        idx = args[arg + first_arg].idx
        idx === nothing || (reach[(idx, offset)] = bits)
    end

    datalayout = f.parent.datalayout
    origins = ArgumentOrigins(datalayout, params, Dict{LLVM.Value,Any}())
    @dispose builder=IRBuilder() begin
        n = OffsetNarrower(f, job.config.target, addressing, origins, reach,
                           am[DomTree], am[LoopInfo], am[ScalarEvolution], builder,
                           LinearForms(datalayout), Dict(), Dict())
        groups = Dict{Dict{Vector{Int},Int64},Vector{ArgumentAccess}}()
        order = valtype(groups)[]
        for access in argument_accesses!(n)
            group = get!(groups, variable_terms(access.offset)) do
                push!(order, ArgumentAccess[])
                last(order)
            end
            push!(group, access)
        end
        return count(group -> share_index!(n, group), order) > 0
    end
end

function NarrowArgumentOffsetsPass(@nospecialize(job::CompilerJob), entry::String)
    function narrow!(f, am)
        changed = f.name == entry && narrow_argument_offsets!(job, f, am)
        return changed ? PreservedAnalyses(CFGAnalyses) : PreservedAnalyses(AllAnalyses)
    end
    return FunctionPass("GPUNarrowArgumentOffsets", narrow!; analyses=true)
end

# run after the optimizer, which would put the constants back into the indices
function narrow_argument_offsets!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry)
    entry isa String && job.config.kernel && kernel_argument_reach(job) !== nothing &&
        offset_addressing(job.config.target) !== nothing && !launches_itself(mod, entry) || return
    @dispose pb=PassBuilder() begin
        pass = NarrowArgumentOffsetsPass(job, entry)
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
