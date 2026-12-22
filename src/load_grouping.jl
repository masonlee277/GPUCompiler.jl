# loads that a thread can wait for together
#
# A kernel that updates several arrays often loads, computes and stores them one after the other. The
# assembler keeps such an order: it doesn't know that the arrays are disjoint, so it issues no load
# before the stores in front of it, it leaves loads behind long computations, and it splits a block at
# every division that has a slow path. A thread then waits for memory once per array instead of once
# for all of them. This pass moves stores behind the loads of their block that they cannot affect, and
# loads to the first one. The same instructions compute the same values.
#
# Only innermost loops change, such as those over the levels of a column: a thread that waits in every
# iteration takes long, and few threads that can run in the meantime fit if it holds many registers.
# In a kernel without a loop, other threads hide the few waits. Those that copy arrays one after the
# other even take longer if they load from all arrays at once (15 % for ten arrays on a Tesla T4).

is_simple(inst::Union{LLVM.LoadInst,LLVM.StoreInst}) = !inst.volatile && !LLVM.isatomic(inst)

# Do the two accesses reach different memory, or is one of them a load of constant memory?
function are_disjoint(forms::LinearForms, store::LLVM.StoreInst,
                      other::Union{LLVM.LoadInst,LLVM.StoreInst})
    DualScalarSLP._mem_ops_disjoint_by_alias_md(store, other) && return true
    haskey(other.metadata, LLVM.MD_invariant_load) && return true
    spaces = map(inst -> inst.pointer_operand.value_type.addrspace, (store, other))
    # (as in `may_write`, specific address spaces are taken to be disjoint)
    allunique(spaces) && !(0 in spaces) && return true

    traced = map(inst -> trace_pointer(forms, inst.pointer_operand), (store, other))
    nothing in traced && return false
    (base, offset), (other_base, other_offset) = traced
    distance = offset + Int64(-1) * other_offset
    base == other_base && isempty(variable_terms(distance)) && distance.modulus == 64 || return false
    bytes, other_bytes =
        map(inst -> Int(LLVM.abi_size(forms.datalayout, access_type(inst))), (store, other))
    return !(-bytes < constant_term(distance) < other_bytes)
end

function has_side_effects(assembly::LLVM.InlineAsm)
    @static if LLVM.version() >= v"18"
        return LLVM.API.LLVMGetInlineAsmHasSideEffects(assembly) |> Bool
    else
        return occursin("asm sideeffect", string(assembly))
    end
end

# Does the call only compute a value from its arguments? Besides intrinsics, that is assembly such as
# the copies that hide how `narrow_argument_offsets!` computes an index.
function only_computes(call::LLVM.CallBase)
    LLVM.effective_memory_effects(call).access === :none || return false
    callee = call.called_operand
    return callee isa LLVM.InlineAsm ? !has_side_effects(callee) :
           startswith(intrinsic_name(call), "llvm.")
end

# Can the access and this instruction change places, as far as memory is concerned?
function can_pass(forms::LinearForms, access::Union{LLVM.LoadInst,LLVM.StoreInst},
                  inst::LLVM.Instruction)
    if inst isa Union{LLVM.LoadInst,LLVM.StoreInst}
        is_simple(inst) || return false
        access isa LLVM.StoreInst && return are_disjoint(forms, access, inst)
        return inst isa LLVM.LoadInst || are_disjoint(forms, inst, access)
    elseif inst isa LLVM.CallBase
        return only_computes(inst) || intrinsic_name(inst) == "llvm.assume"
    else
        return !(inst isa Union{LLVM.TerminatorInst,LLVM.FenceInst,LLVM.AtomicRMWInst,
                                LLVM.AtomicCmpXchgInst})
    end
end

function sink_stores!(forms::LinearForms, bb::LLVM.BasicBlock)
    count = 0
    # from the last one on, as a store can only follow another one that has moved already
    for store in reverse(filter(inst -> inst isa LLVM.StoreInst, collect(bb.instructions)))
        is_simple(store) || continue
        last_load = nothing
        for inst in Iterators.drop(Iterators.dropwhile(!=(store), bb.instructions), 1)
            can_pass(forms, store, inst) || break
            inst isa LLVM.LoadInst && (last_load = inst)
        end
        last_load === nothing && continue
        move!(store, LLVM.after(last_load))
        count += 1
    end
    return count
end

# the kinds of memory that take long to answer (PTX and GCN number them alike)
loads_global_memory(inst) =
    inst isa LLVM.LoadInst && inst.pointer_operand.value_type.addrspace in (0, 1)

# The places of the instructions that have to move along with a load to compute its address, or
# `nothing` if that takes more than arithmetic.
function address_instructions(load::LLVM.LoadInst, places::Dict{LLVM.Value,Int})
    needed = Set{Int}()
    remaining = LLVM.Value[load.pointer_operand]
    while !isempty(remaining)
        value = pop!(remaining)
        haskey(places, value) && !(places[value] in needed) || continue
        value.value_type isa Union{LLVM.IntegerType,LLVM.PointerType} || return nothing
        value isa Union{LLVM.LoadInst,LLVM.AtomicRMWInst} && return nothing
        value isa LLVM.CallBase && !only_computes(value) && return nothing
        push!(needed, places[value])
        append!(remaining, value.operands)
    end
    return sort!(collect(needed))
end

function hoist_loads!(forms::LinearForms, bb::LLVM.BasicBlock)
    instructions = collect(bb.instructions)
    first_load = findfirst(loads_global_memory, instructions)
    first_load === nothing && return 0
    # what is behind the first load and has not moved to it
    places = Dict{LLVM.Value,Int}(instructions[n] => n for n in first_load+1:length(instructions))
    last_moved = instructions[first_load]
    count = 0
    for n in first_load+1:length(instructions)
        load = instructions[n]
        loads_global_memory(load) && is_simple(load) || continue
        needed = address_instructions(load, places)
        needed === nothing && continue
        between = (instructions[m] for m in first_load+1:n-1 if haskey(places, instructions[m]))
        all(inst -> can_pass(forms, load, inst), between) || continue
        for m in (needed..., n)
            move!(instructions[m], LLVM.after(last_moved))
            last_moved = instructions[m]
            delete!(places, last_moved)
        end
        count += 1
    end
    return count
end

function group_loads!(f::LLVM.Function, loops::LoopInfo; hoist::Bool=true)
    forms = LinearForms(f.parent.datalayout; exact=true)
    count = 0
    for bb in f.blocks
        loop = loops[bb]
        loop !== nothing && isempty(loop.subloops) || continue
        count += sink_stores!(forms, bb)
        hoist && (count += hoist_loads!(forms, bb))
    end
    return count > 0
end

function GroupLoadsPass(; hoist::Bool)
    function group!(f, am)
        changed = group_loads!(f, am[LoopInfo]; hoist)
        return changed ? PreservedAnalyses(CFGAnalyses) : PreservedAnalyses(AllAnalyses)
    end
    return FunctionPass("GPUGroupLoads", group!; analyses=true)
end

function group_loads!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    target = job.config.target
    groups_loads(target) || return
    @dispose pb=PassBuilder() begin
        # loads that come early take registers, which a kernel with a limit is short of
        pass = GroupLoadsPass(hoist = !limits_registers(target))
        register!(pb, pass)
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, pass)
        end
        run!(pb, mod)
    end
    return
end
