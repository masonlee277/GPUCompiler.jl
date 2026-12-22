# two Float32 operations with one instruction
#
# Blackwell GPUs can add, multiply, or multiply and add two pairs of `Float32` numbers with one
# instruction, where every operand is a pair of neighboring registers. This pass finds operations
# of the same kind in a block that can be done together because neither needs the other, starting
# from those of which the surroundings look most alike.
#
# The registers come for free as long as the same values always go together: a value is thus only
# ever paired with one other. (An operand can also be the same value or constant for both.)
#
# Pairs are written as inline assembly, of which the operands are still single numbers. `ptxas`
# assigns neighboring registers to them and removes the moves.
#
# Back-ends also fuse products with sums, but not the lanes of a pair separately. To keep the bits of
# every result, the pass first writes what they are certain to fuse as `llvm.fma`. Where they have a
# choice, it leaves both the product and the sum alone.

const Sum = Union{LLVM.FAddInst,LLVM.FSubInst}

is_float32(v::Value) = v.value_type isa LLVM.FloatType

# the product that `v` is, possibly negated, if it can be fused with a sum in `bb`: back-ends only
# look at one block at a time
function product_in(v::Value, bb::LLVM.BasicBlock)
    v isa LLVM.FNegInst && return product_in(only(v.operands), bb)
    return v isa LLVM.FMulInst && v.parent == bb ? v : nothing
end

# Which operand of a sum is a product that is certainly going to be fused with it? Not one that has
# another user, or that the back-end could find to be equal to one of the `repeated` products.
function fused_operand(inst::Sum, repeated::Set{Value})
    products = [product_in(v, inst.parent) for v in inst.operands]
    i = findfirst(!isnothing, products)
    i === nothing && return nothing
    # (of two products, LLVM fuses the first one with a sum, but leaves differences to `ptxas`)
    inst isa LLVM.FSubInst && count(!isnothing, products) == 2 && return nothing
    v = inst.operands[i]
    return v isa LLVM.FMulInst && !(v in repeated) && length(collect(v.uses)) == 1 ? i : nothing
end

# The products of a function, in groups that a back-end could find to be equal
function products_by_number(f::LLVM.Function, numbers::ValueNumbers)
    products = Dict{Int,Vector{Value}}()
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FMulInst && is_float32(inst) || continue
        push!(get!(Vector{Value}, products, value_number(numbers, inst)), inst)
    end
    return values(products)
end

function fuse_certain_sums!(bb::LLVM.BasicBlock, repeated::Set{Value}, builder::IRBuilder)
    f32 = LLVM.FloatType()
    ft = LLVM.FunctionType(f32, [f32, f32, f32])
    mod = bb.parent.parent
    fma() = haskey(mod.functions, "llvm.fma.f32") ? mod.functions["llvm.fma.f32"] :
                                                    LLVM.Function(mod, "llvm.fma.f32", ft)
    count = 0
    for inst in collect(bb.instructions)
        is_float32(inst) || continue
        position!(builder, LLVM.before(inst))
        if inst isa Sum
            i = fused_operand(inst, repeated)
            i === nothing && continue
            product, other = inst.operands[i], inst.operands[3-i]
            a, b = product.operands
            if inst isa LLVM.FSubInst
                i == 1 ? (other = fneg!(builder, other)) : (a = fneg!(builder, a))
            end
            replace_uses!(inst, call!(builder, ft, fma(), Value[a, b, other]))
            LLVM.erase!(inst)
            LLVM.erase!(product)
        elseif inst isa LLVM.CallInst && intrinsic_name(inst) == "llvm.fmuladd.f32"
            replace_uses!(inst, call!(builder, ft, fma(), Value[inst.arguments...]))
            LLVM.erase!(inst)
        else
            continue
        end
        count += 1
    end
    return count
end

# Can a back-end still fuse this product or sum with another instruction?
is_open(inst::Sum) = any(v -> product_in(v, inst.parent) !== nothing, inst.operands)
function is_open(v::Value)
    v isa Union{LLVM.FMulInst,LLVM.FNegInst} || return false
    return any(v.uses) do use
        user = use.user
        user isa LLVM.Instruction && user.parent == v.parent &&
            (user isa Sum || user isa LLVM.FNegInst && is_open(user))
    end
end

struct PairedOperation
    first::LLVM.Instruction
    second::LLVM.Instruction
    swapped::Bool           # whether to exchange the first two operands of the second one
end

struct PairFinder
    # the instructions of a block, and for each those that have to come before it
    insts::Vector{LLVM.Instruction}
    position::Dict{Value,Int}
    before::Vector{Vector{Int}}
    # the instruction for two of each, or `nothing`
    names::Vector{Union{String,Nothing}}
    # for each instruction the one it is paired with, or 0
    twin::Vector{Int}
    # for each value of the function the one it shares a pair of registers with
    partner::Dict{Value,Value}
    pairs::Vector{PairedOperation}
end

function PairFinder(bb::LLVM.BasicBlock, partner::Dict{Value,Value}, open::Set{Value})
    insts = [inst for inst in bb.instructions if !(inst isa LLVM.PHIInst)]
    position = Dict{Value,Int}(inst => i for (i, inst) in enumerate(insts))
    before = [Int[position[v] for v in unique(inst.operands) if haskey(position, v)] for inst in insts]
    # loads can change places with each other, but not with anything that could write
    writer, loads = 0, Int[]
    for (i, inst) in enumerate(insts)
        is_pure(inst) && continue
        writer == 0 || push!(before[i], writer)
        if inst isa LLVM.LoadInst && !inst.volatile
            push!(loads, i)
        else
            append!(before[i], loads)
            writer, loads = i, Int[]
        end
    end
    before[end] = collect(1:length(insts)-1)
    names = [inst in open ? nothing : paired_name(inst) for inst in insts]
    return PairFinder(insts, position, before, names, zeros(Int, length(insts)), partner,
                      PairedOperation[])
end

function paired_name(inst::LLVM.Instruction)
    is_float32(inst) || return nothing
    inst isa LLVM.FAddInst && return "add.rn.f32x2"
    inst isa LLVM.FSubInst && return "sub.rn.f32x2"
    inst isa LLVM.FMulInst && return "mul.rn.f32x2"
    inst isa LLVM.CallInst && intrinsic_name(inst) == "llvm.fma.f32" && return "fma.rn.f32x2"
    return nothing
end

paired_name(p::PairFinder, v::Value) = haskey(p.position, v) ? p.names[p.position[v]] : nothing

float_operands(inst::LLVM.Instruction) =
    inst isa LLVM.CallInst ? collect(inst.arguments) : collect(inst.operands)

# Does the instruction `i`, or its twin, have to come after `j` or its twin?
function needs(p::PairFinder, i::Int, j::Int)
    targets = (j, p.twin[j])
    seen, stack = BitSet((i, p.twin[i])), filter(!iszero, [i, p.twin[i]])
    while !isempty(stack)
        for k in p.before[pop!(stack)], l in (k, p.twin[k])
            l == 0 && continue
            l in targets && return true
            l in seen || (push!(seen, l); push!(stack, l))
        end
    end
    return false
end

# Can `x` and `y` be one operand? Returns whether they can, and whether that makes them partners.
function one_operand(p::PairFinder, x::Value, y::Value)
    x == y && return (true, false)
    (haskey(p.partner, x) || haskey(p.partner, y)) && return (get(p.partner, x, nothing) == y, false)
    can_pair(v) = !(v isa Union{LLVM.Constant,LLVM.PHIInst})
    return (can_pair(x) && can_pair(y), true)
end

function join!(p::PairFinder, x::Value, y::Value)
    p.partner[x] = y
    p.partner[y] = x
    return
end

# What pairing two operations asks of their operands: the values that become partners, and how much
# speaks for it. Returns `nothing` if it isn't possible.
function operand_pairs(p::PairFinder, xs, ys, results)
    joined, score = Tuple{Value,Value}[], 0
    for (x, y) in zip(xs, ys)
        possible, new = one_operand(p, x, y)
        possible || return nothing
        score += x == y
        new || continue
        any(((u, v),) -> (u, v) != (x, y) && !isdisjoint((u, v), (x, y)), joined) && return nothing
        isdisjoint(results, (x, y)) || return nothing
        push!(joined, (x, y))
        name = paired_name(p, x)
        score += 2 * (name !== nothing && name == paired_name(p, y))
    end
    return joined, score
end

# Pair two instructions, then what they use and what uses them, as far as possible.
function pair_up!(p::PairFinder, a::Value, b::Value)
    (haskey(p.position, a) && haskey(p.position, b) && a != b) || return false
    i, j = p.position[a], p.position[b]
    (p.names[i] !== nothing && p.names[i] == p.names[j] && p.twin[i] == p.twin[j] == 0) || return false
    first(one_operand(p, a, b)) || return false
    (needs(p, i, j) || needs(p, j, i)) && return false

    xs, ys = float_operands(a), float_operands(b)
    found, swapped = operand_pairs(p, xs, ys, (a, b)), false
    if !(a isa LLVM.FSubInst)
        other = operand_pairs(p, xs, [ys[2], ys[1], ys[3:end]...], (a, b))
        if other !== nothing && (found === nothing || other[2] > found[2])
            found, swapped = other, true
        end
    end
    found === nothing && return false

    join!(p, a, b)
    foreach(((x, y),) -> join!(p, x, y), found[1])
    p.twin[i], p.twin[j] = j, i
    push!(p.pairs, PairedOperation(a, b, swapped))
    foreach(((x, y),) -> pair_up!(p, x, y), found[1])
    users(v) = [use.user for use in v.uses]
    if length(users(a)) < 40        # (not worth the time to compare all of them)
        for x in users(a), y in users(b)
            pair_up!(p, x, y)
        end
    end
    return true
end

# Numbers for what the expressions around every instruction look like, the farther the later
function surroundings(p::PairFinder; distance::Int=6)
    kind(inst) = something(paired_name(p, inst), string(inst.opcode))
    shapes = [[hash(kind(inst)) for inst in p.insts]]
    of(v) = haskey(p.position, v) ? last(shapes)[p.position[v]] : UInt(1)
    for _ in 1:distance
        push!(shapes, [hash((kind(inst), map(of, inst.operands), sort!([of(use.user) for use in inst.uses])))
                       for inst in p.insts])
    end
    return shapes
end

function find_pairs!(p::PairFinder)
    candidates = findall(!isnothing, p.names)
    length(candidates) > 1 || return
    try_neighbors(group, reach) =
        for (n, i) in enumerate(group)
            p.twin[i] == 0 || continue
            any(j -> pair_up!(p, p.insts[i], p.insts[j]), group[n+1:min(n + reach, end)])
        end
    for shape in reverse(surroundings(p))
        groups = Dict{UInt,Vector{Int}}()
        foreach(i -> push!(get!(Vector{Int}, groups, shape[i]), i), candidates)
        foreach(group -> try_neighbors(group, 8), sort!(collect(values(groups)); by=g -> (length(g), first(g))))
    end
    for reach in (12, 60)
        try_neighbors(filter(i -> p.twin[i] == 0, candidates), reach)
    end
    return
end

# Order the instructions such that those of a pair follow each other, and what they need comes first.
function in_pairs(p::PairFinder)
    order, done = Vector{Int}[], falses(length(p.insts))
    function emit(i)
        done[i] && return
        group = sort!(filter(!iszero, [i, p.twin[i]]))
        done[group] .= true
        for j in group, k in sort(p.before[j])
            emit(k)
        end
        push!(order, group)
        return
    end
    foreach(emit, eachindex(p.insts))
    return order
end

function emit_pair!(builder::IRBuilder, pair::PairedOperation)
    xs, ys = float_operands(pair.first), float_operands(pair.second)
    pair.swapped && (ys[1:2] = ys[2:-1:1])
    operands = Value[x for xy in zip(xs, ys) for x in xy]
    n = length(xs)
    names = ["a", "b", "c"][1:n]
    packs = [" mov.b64 $name, {\$$(2i), \$$(2i + 1)};" for (i, name) in enumerate(names)]
    assembly = "{ .reg .b64 $(join([names; "r"], ", "));$(join(packs)) $(paired_name(pair.first)) r, $(join(names, ", ")); mov.b64 {\$0, \$1}, r; }"
    T = pair.first.value_type
    ft = LLVM.FunctionType(LLVM.StructType([T, T]), fill(T, 2n))
    call = call!(builder, ft, LLVM.InlineAsm(ft, assembly, "=f,=f" * ",f"^(2n), false), operands)
    for (i, inst) in enumerate((pair.first, pair.second))
        replace_uses!(inst, extract_value!(builder, call, i - 1))
        LLVM.erase!(inst)
    end
    return
end

function write_pairs!(p::PairFinder, builder::IRBuilder)
    isempty(p.pairs) && return
    pair_of = Dict(p.position[x] => pair for pair in p.pairs for x in (pair.first, pair.second))
    terminator = last(p.insts)
    for group in in_pairs(p)
        i = first(group)
        if length(group) == 2
            position!(builder, LLVM.before(terminator))
            emit_pair!(builder, pair_of[i])
        elseif p.insts[i] != terminator
            move!(p.insts[i], LLVM.before(terminator))
        end
    end
    return
end

function reads_in_loop(bb::LLVM.BasicBlock, loops::LoopInfo)
    loop = loops[bb]
    while loop !== nothing
        any(other in loop && any(inst -> inst isa LLVM.LoadInst, other.instructions)
            for other in bb.parent.blocks) && return true
        loop = loop.parent
    end
    return false
end

# Loops that read memory are left as they are: pairs take registers for longer, and the more of them
# a loop needs, the fewer threads can wait at the same time.
function pair_operations!(f::LLVM.Function, am, contracts::Bool)
    blocks = filter(bb -> !reads_in_loop(bb, am[LoopInfo]), collect(f.blocks))
    products() = products_by_number(f, ValueNumbers(am[DomTree], f.parent.datalayout; strict=false))
    @dispose builder=IRBuilder() begin
        fused, open = 0, Set{Value}()
        if contracts
            repeated = Set{Value}(v for equal in products() if length(equal) > 1 for v in equal)
            fused = sum(bb -> fuse_certain_sums!(bb, repeated, builder), blocks; init=0)
            for bb in f.blocks, inst in bb.instructions
                is_float32(inst) && is_open(inst) && push!(open, inst)
            end
            # what is computed once with an open product is another user of it
            for equal in products()
                isdisjoint(equal, open) || union!(open, equal)
            end
        end
        partner = Dict{Value,Value}()
        finders = [PairFinder(bb, partner, open) for bb in blocks]
        foreach(find_pairs!, finders)
        foreach(p -> write_pairs!(p, builder), finders)
        return fused > 0 || any(p -> !isempty(p.pairs), finders)
    end
end

function PairOperationsPass(contracts::Bool)
    function pair!(f, am)
        changed = pair_operations!(f, am, contracts)
        return changed ? PreservedAnalyses(CFGAnalyses) : PreservedAnalyses(AllAnalyses)
    end
    return FunctionPass("GPUPairOperations", pair!; analyses=true)
end

# (after everything else that changes floating-point operations)
function pair_operations!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    pairs_operations(job.config.target) || return
    @dispose pb=PassBuilder() begin
        pass = PairOperationsPass(contracts_products(job.config.target))
        register!(pb, pass)
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, pass)
        end
        run!(pb, mod)
    end
    return
end
