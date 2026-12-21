# alias scopes for kernel arguments
#
# A caller that inspects the arguments of a kernel launch (e.g. the arrays a kernel is
# called with) can establish facts that no compiler can prove: which pointers in the
# arguments reach disjoint memory. `kernel_argument_alias_classes` reports those facts, and
# the pass below attaches them to the memory accesses of the kernel as scoped `noalias`
# metadata, which is what `noalias` arguments become when LLVM inlines a function.
#
# Two-phase pass (`export_streaming::Bool`):
# - Pass 1 (`export_streaming=false`, pre-LSV): attaches `!alias.scope`, `!noalias`, and
#   `!invariant.load` without premature `!nontemporal`.
# - Pass 2 (`export_streaming=true`, post-LSV): re-tags coalesced vector loads/stores and
#   exports write-only streaming scopes (`gpu.writeonly_streaming_scopes` + `!nontemporal`)
#   and read-only L2::256B scopes (`gpu.readonly_l2_256b_scopes`).

# Trace a pointer back to the pointer it was derived from in the arguments of `f`. Returns
# `(param, offset)`, identifying the pointer stored at byte `offset` of LLVM parameter
# `param`, or `nothing` when the pointer cannot be traced back to an argument.
struct ArgumentOrigins
    dl::LLVM.DataLayout
    params::Dict{LLVM.Argument,Int}
    cache::Dict{LLVM.Value,Any}
end

const PENDING = :pending

# where in the arguments does this aggregate value come from?
function aggregate_origin(o::ArgumentOrigins, val::LLVM.Value)
    if val isa LLVM.Argument
        idx = get(o.params, val, nothing)
        idx === nothing && return nothing
        return (idx, 0)
    elseif val isa LLVM.FreezeInst
        return aggregate_origin(o, val.operands[1])
    elseif val isa LLVM.ExtractValueInst
        agg = val.operands[1]
        base = aggregate_origin(o, agg)
        base === nothing && return nothing
        _, offset = aggregate_offset(o.dl, agg.value_type, val.indices)
        return (base[1], base[2] + offset)
    else
        return nothing
    end
end

# where in the (by-reference) arguments is this address?
function address_origin(o::ArgumentOrigins, ptr::LLVM.Value)
    offset = 0
    while true
        if ptr isa LLVM.Argument
            idx = get(o.params, ptr, nothing)
            idx === nothing && return nothing
            return (idx, offset)
        elseif ptr isa LLVM.GetElementPtrInst
            off = LLVM.constant_offset(ptr, o.dl)
            off === nothing && return nothing
            offset += Int(off)
            ptr = ptr.operands[1]
        elseif ptr isa LLVM.BitCastInst || ptr isa LLVM.AddrSpaceCastInst
            ptr = ptr.operands[1]
        else
            return nothing
        end
    end
end

function pointer_origin(o::ArgumentOrigins, val::LLVM.Value)
    cached = get(o.cache, val, nothing)
    cached === PENDING && return PENDING
    haskey(o.cache, val) && return cached
    o.cache[val] = PENDING
    origin = _pointer_origin(o, val)
    if origin === PENDING
        # only derived from a value that is still being traced; trace it again once that
        # value's origin is known
        delete!(o.cache, val)
    else
        o.cache[val] = origin
    end
    return origin
end

function merge_origins(o::ArgumentOrigins, vals)
    origin = PENDING
    for val in vals
        other = pointer_origin(o, val)
        # a cycle back to a value that is being traced adds no new origin
        other === PENDING && continue
        other === nothing && return nothing
        if origin === PENDING
            origin = other
        elseif origin != other
            return nothing
        end
    end
    return origin === PENDING ? nothing : origin
end

function _pointer_origin(o::ArgumentOrigins, val::LLVM.Value)
    if val isa LLVM.GetElementPtrInst || val isa LLVM.BitCastInst ||
       val isa LLVM.AddrSpaceCastInst || val isa LLVM.PtrToIntInst ||
       val isa LLVM.IntToPtrInst || val isa LLVM.FreezeInst
        return pointer_origin(o, val.operands[1])
    elseif val isa LLVM.ConstantExpr
        return nothing
    elseif val isa LLVM.AddInst || val isa LLVM.SubInst || val isa LLVM.OrInst ||
           val isa LLVM.AndInst
        # pointer arithmetic on integers: at most one side may be derived from a pointer
        lhs, rhs = val.operands
        a = pointer_origin(o, lhs)
        b = pointer_origin(o, rhs)
        if val isa LLVM.SubInst
            return b === nothing ? a : nothing
        elseif a === nothing
            return b
        elseif b === nothing
            return a
        else
            return nothing
        end
    elseif val isa LLVM.PHIInst
        return merge_origins(o, [first(x) for x in val.incoming])
    elseif val isa LLVM.SelectInst
        return merge_origins(o, val.operands[2:3])
    elseif val isa LLVM.ExtractValueInst
        return aggregate_origin(o, val)
    elseif val isa LLVM.LoadInst
        return address_origin(o, val.operands[1])
    else
        return nothing
    end
end

# the pointer operands of a memory-accessing instruction, or `nothing` if it isn't one
function accessed_pointers(inst::LLVM.Instruction)
    if inst isa LLVM.LoadInst
        return (inst.operands[1],)
    elseif inst isa LLVM.StoreInst
        return (inst.operands[2],)
    elseif inst isa LLVM.AtomicRMWInst || inst isa LLVM.AtomicCmpXchgInst
        return (inst.operands[1],)
    elseif inst isa LLVM.CallInst
        callee = inst.called_operand
        callee isa LLVM.Function || return nothing
        name = callee.name
        if startswith(name, "llvm.memcpy") || startswith(name, "llvm.memmove")
            return (inst.operands[1], inst.operands[2])
        elseif startswith(name, "llvm.memset")
            return (inst.operands[1],)
        end
    end
    return nothing
end

function new_scope_node(operands...)
    TemporaryMDNode() do temp
        replace_temporary!(temp, MDNode([temp.node, operands...]))
    end
end

function append_metadata!(inst::LLVM.Instruction, kind, nodes)
    md = LLVM.metadata(inst)
    existing = haskey(md, kind) ? collect(md[kind].operands) : Metadata[]
    md[kind] = MDNode(unique(vcat(existing, nodes)))
end

struct ArgumentAliasScopes
    job::CompilerJob
    entry::String
    export_streaming::Bool
end

function (self::ArgumentAliasScopes)(mod::LLVM.Module)
    job = self.job
    job.config.entry_abi === :specfunc || return false
    spec = kernel_argument_alias_classes(job)
    spec === nothing && return false
    haskey(mod.functions, self.entry) || return false
    f = mod.functions[self.entry]
    isdeclaration(f) && return false

    # map Julia-level arguments to LLVM parameters
    args = classify_arguments(job, f.function_type)
    params = Dict{LLVM.Argument,Int}()
    for arg in args
        arg.idx === nothing && continue
        params[f.parameters[arg.idx]] = arg.idx
    end
    classes = Dict{Tuple{Int,Int},Int}()
    for (argidx, offset, class) in spec
        idx = args[argidx].idx
        idx === nothing && continue
        classes[(idx, offset)] = class
    end
    all_classes = sort!(unique(values(classes)))
    length(all_classes) >= 2 || return false

    # find the class of every access we can trace to an argument
    o = ArgumentOrigins(mod.datalayout, params, Dict{LLVM.Value,Any}())
    tagged = Tuple{LLVM.Instruction,Vector{Int}}[]
    for bb in f.blocks, inst in bb.instructions
        ptrs = accessed_pointers(inst)
        ptrs === nothing && continue
        inst_classes = Int[]
        for ptr in ptrs
            origin = pointer_origin(o, ptr)
            origin isa Tuple || (empty!(inst_classes); break)
            class = get(classes, origin, nothing)
            class === nothing && (empty!(inst_classes); break)
            push!(inst_classes, class)
        end
        isempty(inst_classes) && continue
        push!(tagged, (inst, unique!(inst_classes)))
    end
    isempty(tagged) && return false

    domain = new_scope_node(MDString("$(self.entry) arguments"))
    scopes = Dict(class => new_scope_node(domain, MDString("$(self.entry) argument class $class"))
                  for class in all_classes)
    for (inst, inst_classes) in tagged
        # On re-tagging pass (export_streaming=true), replace any prior scopes for this entry
        # with fresh unified scopes so instructions don't accumulate duplicate scope lists.
        if self.export_streaming
            md = LLVM.metadata(inst)
            md[LLVM.MD_alias_scope] = MDNode(Metadata[scopes[c] for c in inst_classes])
            others = Metadata[scopes[c] for c in all_classes if !(c in inst_classes)]
            if isempty(others)
                delete!(md, LLVM.MD_noalias)
            else
                md[LLVM.MD_noalias] = MDNode(others)
            end
        else
            append_metadata!(inst, LLVM.MD_alias_scope, Metadata[scopes[c] for c in inst_classes])
            others = Metadata[scopes[c] for c in all_classes if !(c in inst_classes)]
            isempty(others) || append_metadata!(inst, LLVM.MD_noalias, others)
        end
    end

    invariant = kernel_argument_invariant_loads(job)
    streaming = self.export_streaming ? kernel_argument_streaming_stores(job) : false
    l2_256b   = self.export_streaming ? kernel_argument_l2_256b_loads(job)    : false
    if invariant === false && streaming === false && l2_256b === false
        return true
    end

    invariant_classes = (invariant === false || invariant === true) ? nothing : Set{Int}(invariant)
    streaming_classes = (streaming === false || streaming === true) ? nothing : Set{Int}(streaming)
    l2_256b_classes   = (l2_256b === false   || l2_256b === true)   ? nothing : Set{Int}(l2_256b)

    written = Set{Int}()
    read = Set{Int}()
    tagged_classes = Dict{LLVM.Instruction,Vector{Int}}(tagged)
    function ptr_class(ptr::LLVM.Value)
        origin = pointer_origin(o, ptr)
        origin isa Tuple || return nothing
        return get(classes, origin, nothing)
    end

    all_writes_attributed = true
    all_reads_attributed = true
    global_as = Set(LLVM.addrspace(ptr.value_type)
                    for (inst, _) in tagged for ptr in accessed_pointers(inst))
    need_reads = (streaming !== false)
    for bb in f.blocks, inst in bb.instructions
        if orders_memory(inst)
            all_writes_attributed = false
            all_reads_attributed = false
            break
        end
        if may_write(inst, global_as)
            if inst isa LLVM.CallInst && accessed_pointers(inst) !== nothing
                c = ptr_class(inst.operands[1])
                if c === nothing
                    all_writes_attributed = false
                else
                    push!(written, c)
                end
            else
                inst_classes = get(tagged_classes, inst, nothing)
                if inst_classes === nothing
                    all_writes_attributed = false
                else
                    union!(written, inst_classes)
                end
            end
        end
        if need_reads && may_read(inst, global_as)
            if inst isa LLVM.CallInst && accessed_pointers(inst) !== nothing
                c = ptr_class(inst.operands[2])
                if c === nothing
                    all_reads_attributed = false
                else
                    push!(read, c)
                end
            else
                inst_classes = get(tagged_classes, inst, nothing)
                if inst_classes === nothing
                    all_reads_attributed = false
                else
                    union!(read, inst_classes)
                end
            end
        end
    end

    # 1. Read-only classes (`c ∉ written`): !invariant.load and L2::256B scope export
    if all_writes_attributed
        if invariant !== false && (invariant_classes === nothing || !isempty(invariant_classes))
            for (inst, inst_classes) in tagged
                inst isa LLVM.LoadInst || continue
                any(in(written), inst_classes) && continue
                invariant_classes === nothing || all(in(invariant_classes), inst_classes) || continue
                LLVM.metadata(inst)[LLVM.MD_invariant_load] = MDNode(Metadata[])
            end
        end
        if l2_256b !== false && (l2_256b_classes === nothing || !isempty(l2_256b_classes))
            ro_scopes = Metadata[MDString(self.entry)]
            for c in all_classes
                c in written && continue
                (l2_256b_classes === nothing || c in l2_256b_classes) || continue
                push!(ro_scopes, MDString("$(self.entry) argument class $c"))
            end
            if length(ro_scopes) > 1
                push!(get!(mod.metadata, "gpu.readonly_l2_256b_scopes").operands,
                      MDNode(ro_scopes))
            end
        end
    end

    # 2. Mathematically proven write-only classes (`c ∈ written && c ∉ read`):
    #    export scope names + !nontemporal AFTER LSV/vectorization so late PTX lowering
    #    emits `STG.E.NA desc[UR4]` (v1/v2/v4/v8) without interfering with LSV!
    if need_reads && all_reads_attributed &&
       (streaming_classes === nothing || !isempty(streaming_classes))
        wo_classes = Set{Int}()
        for c in written
            c in read && continue
            (streaming_classes === nothing || c in streaming_classes) || continue
            push!(wo_classes, c)
        end
        if !isempty(wo_classes)
            caller_certified = streaming_classes !== nothing ? Int32(1) : Int32(0)
            wo_scopes = Metadata[MDString(self.entry), ConstantInt(caller_certified)]
            for c in sort!(collect(wo_classes))
                push!(wo_scopes, MDString("$(self.entry) argument class $c"))
            end
            push!(get!(mod.metadata, "gpu.writeonly_streaming_scopes").operands,
                  MDNode(wo_scopes))
            nt_md = MDNode(Metadata[ConstantInt(Int32(1))])
            for (inst, inst_classes) in tagged
                inst isa LLVM.StoreInst || continue
                all(in(wo_classes), inst_classes) || continue
                LLVM.metadata(inst)[LLVM.MD_nontemporal] = nt_md
            end
        end
    end

    return true
end

# Runtime/compiler intrinsics that never write to kernel argument memory (some lack an LLVM
# `memory` attribute on their declaration before intrinsic lowering removes or links them).
const NON_ARGUMENT_WRITING_CALLS = (
    "julia.get_pgcstack",
    "julia.ptls_states",
    "llvm.trap",
    "gpu_exception_site",
    "gpu_signal_exception",
    "gpu_report_exception",
    "gpu_report_oom",
    "gpu_report_exception_frame",
    "gpu_report_exception_name",
)

# Does `val` trace directly to thread-private stack storage, constant globals, or GPU
# runtime kernel state, which cannot alias any global-memory kernel argument?
function is_non_argument_storage(val::LLVM.Value)
    for _ in 1:64
        if val isa LLVM.AllocaInst
            return true
        elseif val isa LLVM.GlobalVariable && LLVM.isconstant(val)
            return true
        elseif val isa LLVM.CallInst
            callee = val.called_operand
            return callee isa LLVM.Function && callee.name == "julia.gpu.state_getter"
        elseif val isa LLVM.GetElementPtrInst || val isa LLVM.BitCastInst ||
               val isa LLVM.AddrSpaceCastInst || val isa LLVM.IntToPtrInst ||
               val isa LLVM.PtrToIntInst || val isa LLVM.ExtractValueInst ||
               val isa LLVM.FreezeInst || val isa LLVM.ConstantExpr
            val = val.operands[1]
        else
            return false
        end
    end
    return false
end

# Can this instruction synchronize with writes by other CTAs or the host?
# Such instructions forbid marking any argument class `!invariant.load`, even if the
# synchronizing access itself targets a different tagged class.
function orders_memory(inst::LLVM.Instruction)
    if inst isa LLVM.FenceInst
        return true
    elseif inst isa LLVM.LoadInst
        return inst.volatile || LLVM.isatomic(inst)
    elseif inst isa LLVM.AtomicRMWInst
        return inst.volatile || LLVM.is_acquire_or_stronger(inst.ordering)
    elseif inst isa LLVM.AtomicCmpXchgInst
        return inst.volatile ||
               LLVM.is_acquire_or_stronger(LLVM.merged_ordering(inst.success_ordering,
                                                                 inst.failure_ordering))
    end
    return false
end

@inline function _argument_memory_mask()
    return LLVM.version() >= v"21" ?
        LLVM.MemoryEffects(:readwrite; inaccessiblemem=:none, errnomem=:none) :
        LLVM.MemoryEffects(:readwrite; inaccessiblemem=:none)
end

# Can this instruction write memory that is visible to the kernel's arguments?
#
# XXX: this assumes that distinct non-generic address spaces are disjoint, which holds for
#      PTX (where `global_as` is the global address space) but not for every target.
function may_write(inst::LLVM.Instruction, global_as,
                   visited::Union{Nothing,Set{LLVM.Function}}=nothing)
    if orders_memory(inst)
        return true
    elseif inst isa LLVM.StoreInst || inst isa LLVM.AtomicRMWInst ||
           inst isa LLVM.AtomicCmpXchgInst
        ptr = inst isa LLVM.StoreInst ? inst.operands[2] : inst.operands[1]
        as = LLVM.addrspace(ptr.value_type)
        (as == 0 || 0 in global_as || as in global_as) || return false
        return !is_non_argument_storage(ptr)
    elseif inst isa LLVM.CallBase
        if accessed_pointers(inst) !== nothing
            # memcpy/memmove/memset write only through operand 1
            dst = inst.operands[1]
            as = LLVM.addrspace(dst.value_type)
            (as == 0 || 0 in global_as || as in global_as) || return false
            return !is_non_argument_storage(dst)
        end
        # Check effective memory effects BEFORE `callee isa LLVM.Function` so pure or
        # read-only InlineAsm (e.g. `rcp.approx`, `createpolicy`, `ld.global.nc`) and
        # `@llvm.assume` (`inaccessiblemem`) never poison write attribution.
        mask = _argument_memory_mask()
        (LLVM.effective_memory_effects(inst) & mask).access in (:write, :readwrite) ||
            return false
        callee = inst.called_operand
        callee isa LLVM.Function || return true
        name = callee.name
        # barriers, stack-lifetime markers, and GPU exception/TLS intrinsics don't write
        # kernel argument memory
        (startswith(name, "llvm.nvvm.barrier") || startswith(name, "llvm.lifetime.") ||
         name in NON_ARGUMENT_WRITING_CALLS) && return false
        # inspect helper definitions in this module (e.g. cold exception thunks) rather than
        # failing conservatively
        if !isdeclaration(callee)
            seen = visited === nothing ? Set{LLVM.Function}() : visited
            callee in seen && return false
            push!(seen, callee)
            for cbb in callee.blocks, cinst in cbb.instructions
                may_write(cinst, global_as, seen) && return true
            end
            return false
        end
        return true
    end
    return false
end

# Can this instruction read memory that is visible to the kernel's arguments?
function may_read(inst::LLVM.Instruction, global_as,
                  visited::Union{Nothing,Set{LLVM.Function}}=nothing)
    if orders_memory(inst)
        return true
    elseif inst isa LLVM.LoadInst || inst isa LLVM.AtomicRMWInst ||
           inst isa LLVM.AtomicCmpXchgInst
        ptr = inst.operands[1]
        as = LLVM.addrspace(ptr.value_type)
        (as == 0 || 0 in global_as || as in global_as) || return false
        return !is_non_argument_storage(ptr)
    elseif inst isa LLVM.StoreInst || inst isa LLVM.FenceInst
        return false
    elseif inst isa LLVM.CallBase
        if accessed_pointers(inst) !== nothing
            callee = inst.called_operand
            callee isa LLVM.Function && startswith(callee.name, "llvm.memset") && return false
            src = inst.operands[2]
            as = LLVM.addrspace(src.value_type)
            (as == 0 || 0 in global_as || as in global_as) || return false
            return !is_non_argument_storage(src)
        end
        # Check effective memory effects BEFORE `callee isa LLVM.Function`!
        mask = _argument_memory_mask()
        (LLVM.effective_memory_effects(inst) & mask).access in (:read, :readwrite) ||
            return false
        callee = inst.called_operand
        callee isa LLVM.Function || return true
        name = callee.name
        (startswith(name, "llvm.nvvm.barrier") || startswith(name, "llvm.lifetime.") ||
         name in NON_ARGUMENT_WRITING_CALLS) && return false
        if LLVM.terminator(LLVM.parent(inst)) isa LLVM.UnreachableInst
            return false
        end
        if !isdeclaration(callee)
            seen = visited === nothing ? Set{LLVM.Function}() : visited
            callee in seen && return false
            push!(seen, callee)
            for cbb in callee.blocks, cinst in cbb.instructions
                may_read(cinst, global_as, seen) && return true
            end
            return false
        end
        return true
    end
    return false
end

ArgumentAliasScopesPass(job, entry; export_streaming::Bool=false) =
    ModulePass(export_streaming ? "GPUArgumentAliasScopesStreaming" : "GPUArgumentAliasScopes",
               ArgumentAliasScopes(job, entry, export_streaming))
