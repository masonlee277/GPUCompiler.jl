# one pointer for arguments that are the same
#
# An array that several arguments of a kernel hold, for example the grid of each of its fields, reaches
# it as several pointers. No compiler can know that they are equal, so it loads through each of them,
# keeps each in a register, and repeats what it computes from the numbers. Only the caller sees it, and
# reports it with `kernel_argument_same_pointers`. This pass then reads the first of the pointers in the
# place of the others. The rest is up to the passes behind it, which merge equal loads.

struct SamePointers
    job::CompilerJob
    entry::String
end

SamePointersPass(job, entry) = ModulePass("GPUSamePointers", SamePointers(job, entry))

function (self::SamePointers)(mod::LLVM.Module)
    job = self.job
    job.config.entry_abi === :specfunc || return false
    same = kernel_argument_same_pointers(job)
    (same === nothing || isempty(same)) && return false
    haskey(mod.functions, self.entry) || return false
    f = mod.functions[self.entry]
    isdeclaration(f) && return false

    # Arguments are references to their fields, or values. A pointer that is an argument by itself is a
    # value, too: what is loaded through it isn't an argument
    args = classify_arguments(job, f.function_type)
    references, aggregates = Dict{LLVM.Argument,Int}(), Dict{LLVM.Argument,Int}()
    for arg in args
        arg.idx === nothing && continue
        arg.cc === BITS_REF && (references[f.parameters[arg.idx]] = arg.idx)
        arg.cc === BITS_VALUE && (aggregates[f.parameters[arg.idx]] = arg.idx)
    end
    firsts = Dict((args[arg].idx, offset) => (args[first_arg], first_offset)
                  for (arg, offset, first_arg, first_offset) in same
                  if args[arg].idx !== nothing && args[first_arg].idx !== nothing)
    # (also the first pointer is read in this way: LLVM doesn't merge fields that are taken in other steps)
    for (arg, offset) in unique(values(firsts))
        firsts[(arg.idx, offset)] = (arg, offset)
    end

    dl = mod.datalayout
    by_reference = ArgumentOrigins(dl, references, Dict{LLVM.Value,Any}())
    by_value = ArgumentOrigins(dl, aggregates, Dict{LLVM.Value,Any}())
    changed = false
    @dispose builder=IRBuilder() begin
        for bb in f.blocks, inst in collect(bb.instructions)
            origin = if inst isa LLVM.LoadInst
                address_origin(by_reference, inst.operands[1])
            elseif inst isa LLVM.ExtractValueInst
                aggregate_origin(by_value, inst)
            end
            first = get(firsts, origin, nothing)
            first === nothing && continue
            LLVM.abi_size(dl, inst.value_type) == sizeof(Ptr{Cvoid}) || continue
            position!(builder, LLVM.before(inst))
            pointer = argument_field!(builder, dl, f.parameters[first[1].idx], first[1].cc, first[2], inst.value_type)
            pointer === nothing && continue
            LLVM.replace_uses!(inst, pointer)
            LLVM.erase!(inst)
            changed = true
        end
    end
    return changed
end

# The field of type `T` at byte `offset` of an argument, or `nothing` if the argument has another one there
function argument_field!(builder, dl, param, cc, offset, T)
    if cc === BITS_REF
        address = inbounds_gep!(builder, LLVM.Int8Type(), param, [ConstantInt(offset)])
        return load!(builder, T, address)
    end
    path = Int[]
    S = param.value_type
    while S isa LLVM.StructType || S isa LLVM.ArrayType
        if S isa LLVM.StructType
            i = LLVM.element_at(dl, S, offset)
            offset -= LLVM.offsetof(dl, S, i)
            S = LLVM.elements(S)[i]
            push!(path, i - 1)
        else
            S = LLVM.element_type(S)
            i, offset = divrem(offset, LLVM.abi_size(dl, S))
            push!(path, i)
        end
    end
    S == T && offset == 0 || return nothing
    return foldl((value, i) -> extract_value!(builder, value, i), path; init=param)
end
