# which arrays of its arguments a kernel reaches
#
# Some facts about the arguments of a kernel are only known when it is launched, such as which of its arrays share
# memory. To use them, and to tell what a kernel reads and writes, one has to know which pointer in the arguments an
# address was made from. A wrong answer gives wrong results, so this stands on one rule of LLVM and on nothing else:
#
#   What `getelementptr` makes from a pointer may only reach the object of that pointer, whatever the index is
#   (https://llvm.org/docs/LangRef.html#pointer-aliasing-rules). Everything else is undefined.
#
# So only pointers are followed: from the arguments through `getelementptr`, casts, choices, loops, and functions with a
# body. Whoever calculates with an address as a whole number gets the answer "unknown", and so does everything that
# isn't in this file. Nothing has to be known about numbers.
#
# What this does NOT say:
# - Two different pointers may well point to the same memory, such as two views of an array. Whether they do is a
#   question to the launch: the marks of `ArgumentAliasScopes` and joined launches ask by the class of a pointer
#   (`kernel_argument_alias_classes`), and graphs of launches compare addresses.
# - An object is a whole allocation. A kernel that leaves its view, but not the array behind it, is still in it.
# - A program can add the distance between two arrays to a pointer, if it gets that distance as data. For LLVM that is
#   undefined, and nobody can see it in the code. If the distance is calculated from addresses, the answer is "unknown".

# a pointer in the arguments: the LLVM parameter, and the offset in bytes
const PointerSet = Set{Tuple{Int,Int}}
# memory that belongs to the launch, or never changes: the stack, shared memory, the parameters, and constants
const OWN_MEMORY = PointerSet(((0, 0),))
# Null, which no array contains. An address that may be null still has to be one of the others where memory is read or
# written. But what `getelementptr` makes from null is the index itself, and that can be the address of anything.
const NULL = PointerSet(((-1, 0),))

# where a value of type `T` has pointers, in bytes. `nothing` if its layout isn't known
function pointer_offsets(@nospecialize(T))
    offsets = Int[]
    return find_pointers!(offsets, T, 0) ? offsets : nothing
end
function find_pointers!(offsets, @nospecialize(T), base)
    T isa DataType && isbitstype(T) || return false
    if isprimitivetype(T)
        # (all other types with the size of a pointer may be one)
        sizeof(T) == sizeof(Int) && !(T <: Union{Integer,AbstractFloat}) && push!(offsets, base)
        return true
    end
    return all(i -> find_pointers!(offsets, fieldtype(T, i), base + Int(fieldoffset(T, i))), 1:fieldcount(T))
end

# by the parameter of a kernel: its number, where it has pointers, and whether the code gets its address
const Parameters = Dict{LLVM.Argument,Tuple{Int,Union{Nothing,Vector{Int}},Bool}}

# a value, or the field of a struct that these indices lead to
const FieldOf = Tuple{LLVM.Value,Vector{Int}}
# the pointers that it may come from, `nothing` if that isn't known, or `missing` if nobody has said anything yet
const Origins = Union{Missing,Nothing,PointerSet}

struct ArgumentPointers
    datalayout::LLVM.DataLayout
    parameters::Parameters
    # the kernel, and the functions with a body that it reaches
    functions::Vector{LLVM.Function}
    # all calls of these, if they are only called directly. The others aren't in here
    calls::Dict{LLVM.Function,Vector{LLVM.CallBase}}
    # the parameters of the kernel that hold what the launch has put there
    unchanged::Set{LLVM.Argument}
    answers::Dict{FieldOf,Origins}
    # those that may still change
    unsettled::Vector{FieldOf}
end

"""
    ArgumentPointers(job::CompilerJob, f::LLVM.Function; post_optimization=false)

For questions about the pointers in the kernel `f`, see [`pointers_of`](@ref). `post_optimization` is for code that has
the state of the kernel as its first parameter. Make a new one after the code was changed.
"""
function ArgumentPointers(@nospecialize(job::CompilerJob), f::LLVM.Function; post_optimization::Bool=false)
    parameters = Parameters()
    for arg in classify_arguments(job, f.function_type; post_optimization)
        arg.idx === nothing && continue
        parameter = f.parameters[arg.idx]
        by_reference = arg.cc in (BITS_REF, KERNEL_STATE) && parameter.value_type isa LLVM.PointerType
        parameters[parameter] = (arg.idx, arg.cc === MUT_REF ? nothing : pointer_offsets(arg.typ), by_reference)
    end
    return ArgumentPointers(f.parent.datalayout, parameters, f)
end

function ArgumentPointers(datalayout::LLVM.DataLayout, parameters::Parameters, f::LLVM.Function)
    functions, calls = [f], Dict{LLVM.Function,Vector{LLVM.CallBase}}()
    for g in functions, bb in g.blocks, inst in bb.instructions
        inst isa LLVM.CallBase && has_body(inst.called_operand) || continue
        push!(get!(calls, inst.called_operand, LLVM.CallBase[]), inst)
        inst.called_operand in functions || push!(functions, inst.called_operand)
    end
    # (who has the address of a function, also after a cast, may call it with anything. And so may a function that is only
    # called by its address: its calls aren't among these)
    filter!(((g, counted),) -> all(use -> use.user in counted && is_direct_call(use.user, g), g.uses), calls)
    pointers = ArgumentPointers(datalayout, parameters, functions, calls, Set{LLVM.Argument}(), Dict{FieldOf,Origins}(), FieldOf[])
    # (a kernel that is used in its own module may be called there with anything)
    for (parameter, (_, _, by_reference)) in parameters
        isempty(f.uses) && (!by_reference || is_only_read(pointers, parameter)) && push!(pointers.unchanged, parameter)
    end
    return pointers
end

is_direct_call(user, f::LLVM.Function) =
    user isa LLVM.CallBase && user.called_operand == f && !(f in user.arguments) &&
    [argument.value_type for argument in user.arguments] == [parameter.value_type for parameter in f.parameters]

# Is the memory behind this address only read, whoever gets it? What the kernel has written itself isn't what the launch
# has put there.
function is_only_read(pointers::ArgumentPointers, parameter::LLVM.Argument)
    seen, addresses = Set{LLVM.Value}(), LLVM.Value[parameter]
    while !isempty(addresses)
        address = pop!(addresses)
        address in seen && continue
        push!(seen, address)
        for use in address.uses
            user = use.user
            if user isa LLVM.LoadInst || user isa LLVM.CallBase && marks_lifetime(user)
                continue
            elseif user isa Union{LLVM.GetElementPtrInst,LLVM.BitCastInst,LLVM.AddrSpaceCastInst,LLVM.PHIInst,LLVM.SelectInst}
                push!(addresses, user)
            elseif user isa LLVM.CallBase && user.called_operand isa LLVM.Function
                callee = user.called_operand
                if startswith(callee.name, r"llvm\.mem(cpy|move)\.") && user.arguments[1] != address
                    continue
                elseif has_body(callee) && callee in pointers.functions
                    append!(addresses, (p for (p, given) in zip(callee.parameters, user.arguments) if given == address))
                else
                    return false
                end
            else
                return false
            end
        end
    end
    return true
end

has_body(callee) = callee isa LLVM.Function && !isdeclaration(callee)

"""
    pointers_of(pointers::ArgumentPointers, address::LLVM.Value)

The pointers in the arguments that `address` may have been made from, as pairs of an LLVM parameter and an offset in
bytes, or `nothing` if that isn't known. The set lacks none. `(0, 0)` in it stands for memory of the kernel's own.
"""
function pointers_of(pointers::ArgumentPointers, address::LLVM.Value)
    look_up!(pointers, address, Int[])
    # Loops hand values back to where they began. A set only grows, and what is unknown stays unknown, so this ends
    changed = true
    while changed
        changed, n = false, 0
        # (an answer asks for further ones, which come behind)
        while n < length(pointers.unsettled)
            key = pointers.unsettled[n+=1]
            before = pointers.answers[key]
            after = one_of((before, trace!(pointers, key...)))
            changed |= !isequal(before, after)
            pointers.answers[key] = after
        end
    end
    empty!(pointers.unsettled)
    found = look_up!(pointers, address, Int[])
    (found === missing || found === nothing || found == NULL) && return nothing
    return setdiff(found, NULL)
end

"""
    pointer_origin(pointers::ArgumentPointers, address::LLVM.Value)

The one pointer in the arguments that `address` was made from, as an LLVM parameter and an offset in bytes, or `nothing`
if it may be another one, too.
"""
function pointer_origin(pointers::ArgumentPointers, address::LLVM.Value)
    found = pointers_of(pointers, address)
    return found === nothing || length(found) != 1 || found == OWN_MEMORY ? nothing : only(found)
end

# one of several values: any of them
function one_of(answers)
    known = PointerSet()
    any_known = false
    for answer in answers
        answer === nothing && return nothing
        answer === missing && continue
        any_known = true
        union!(known, answer)
    end
    return any_known ? known : missing
end

function look_up!(pointers::ArgumentPointers, value::LLVM.Value, path::Vector{Int})
    if value isa LLVM.Argument && haskey(pointers.parameters, value)
        # (every launch has its own parameters. What is loaded from them is another question, see `trace!`)
        return last(pointers.parameters[value]) ? OWN_MEMORY : in_parameter(pointers, value, 0, value.value_type, path)
    elseif value isa LLVM.GlobalVariable
        return value.value_type.addrspace in (3, 4, 5) || value.constant ? OWN_MEMORY : nothing
    elseif value isa Union{LLVM.Instruction,LLVM.Argument}
        return get!(pointers.answers, (value, path)) do
            push!(pointers.unsettled, (value, path))
            missing
        end
    end
    # (`undef` may be anything, and other constants can be the address of an array)
    return value isa LLVM.Constant && LLVM.isnull(value) ? NULL : nothing
end

# where a value comes from, if the other answers are right
function trace!(pointers::ArgumentPointers, value::LLVM.Value, path::Vector{Int})
    ask(v, path=path) = look_up!(pointers, v, path)
    if value isa LLVM.GetElementPtrInst
        # (LLVM has made pointer arithmetic of whole numbers into this, too, and Julia does so with `a + (b - a)`)
        any(index -> is_made_of_addresses(pointers, index), value.operands[2:end]) && return nothing
        base = ask(value.operands[1])
        return base isa Set && !isdisjoint(base, NULL) ? nothing : base
    elseif value isa LLVM.BitCastInst
        return value.value_type isa LLVM.PointerType ? ask(value.operands[1]) : nothing
    elseif value isa Union{LLVM.AddrSpaceCastInst,LLVM.IntToPtrInst,LLVM.FreezeInst}
        return ask(value.operands[1])
    elseif value isa LLVM.PtrToIntInst
        return holds_address(value.value_type) ? ask(value.operands[1]) : nothing
    elseif value isa LLVM.PHIInst
        return one_of([ask(first(incoming)) for incoming in value.incoming])
    elseif value isa LLVM.SelectInst
        return one_of([ask(choice) for choice in value.operands[2:3]])
    elseif value isa LLVM.AllocaInst
        return OWN_MEMORY
    elseif value isa LLVM.LoadInst
        place = constant_place(pointers, value.operands[1])
        place === nothing && return nothing
        variable, offset = place
        variable isa LLVM.Argument && return in_parameter(pointers, variable, offset, value.value_type, path)
        stored = isempty(path) ? stored_on_stack(pointers, variable, offset, value.value_type) : nothing
        return stored === nothing ? nothing : one_of([ask(v) for v in stored])
    elseif value isa LLVM.ExtractValueInst
        return ask(value.operands[1], [collect(Int, value.indices); path])
    elseif value isa LLVM.InsertValueInst
        # A field of a struct that the kernel has put together: the value that was put in as a whole, or around it
        at = collect(Int, value.indices)
        n = min(length(at), length(path))
        at[1:n] == path[1:n] || return ask(value.operands[1])
        return length(at) <= length(path) ? ask(value.operands[2], path[n+1:end]) : nothing
    elseif value isa LLVM.CallBase && has_body(value.called_operand)
        return one_of([ask(result) for result in returned_values(value.called_operand)])
    elseif value isa LLVM.Argument
        given = given_arguments(pointers, value)
        return given === nothing ? nothing : one_of([ask(v) for v in given])
    end
    return nothing
end

# what a function is called with for one of its parameters, in all calls, or `nothing` if there may be others
function given_arguments(pointers::ArgumentPointers, parameter::LLVM.Argument)
    n = findfirst(f -> parameter in f.parameters, pointers.functions)
    (n === nothing || !haskey(pointers.calls, pointers.functions[n])) && return nothing
    number = findfirst(==(parameter), collect(pointers.functions[n].parameters))
    return LLVM.Value[call.arguments[number] for call in pointers.calls[pointers.functions[n]]]
end

returned_values(f::LLVM.Function) =
    [only(inst.operands) for bb in f.blocks for inst in bb.instructions if inst isa LLVM.RetInst && !isempty(inst.operands)]

holds_address(T::LLVMType) = T isa LLVM.PointerType || T isa LLVM.IntegerType && T.width == 8 * sizeof(Int)

# what a load from a parameter returns, or a field of it: exactly one of its pointers
function in_parameter(pointers::ArgumentPointers, parameter::LLVM.Argument, offset::Int, T::LLVMType, path::Vector{Int})
    parameter in pointers.unchanged || return nothing
    number, offsets, _ = pointers.parameters[parameter]
    F, inside = aggregate_offset(pointers.datalayout, T, path)
    at = offset + Int(inside)
    return offsets !== nothing && at in offsets && holds_address(F) ? PointerSet(((number, at),)) : nothing
end

# the variable on the stack, or the parameter of the kernel, that an address points into, and how many bytes from its
# start. `nothing` for any other address, and if that isn't constant
function constant_place(pointers::ArgumentPointers, address::LLVM.Value, depth::Int=0)
    offset = 0
    while true
        if address isa LLVM.AllocaInst || address isa LLVM.Argument && haskey(pointers.parameters, address)
            return address isa LLVM.AllocaInst || last(pointers.parameters[address]) ? (address, offset) : nothing
        elseif address isa LLVM.Argument
            # the same place in all calls of this function (which may call itself)
            given = depth > 8 ? nothing : given_arguments(pointers, address)
            given === nothing && return nothing
            places = unique!([constant_place(pointers, v, depth + 1) for v in given])
            length(places) == 1 && only(places) !== nothing || return nothing
            variable, start = only(places)
            # (a variable of the caller may have been changed by the function)
            return variable isa LLVM.Argument ? (variable, start + offset) : nothing
        elseif address isa LLVM.GetElementPtrInst
            constant = LLVM.constant_offset(address, pointers.datalayout)
            constant === nothing && return nothing
            offset += Int(constant)
            address = address.operands[1]
        elseif address isa Union{LLVM.BitCastInst,LLVM.AddrSpaceCastInst}
            address = address.operands[1]
        else
            return nothing
        end
    end
end

# The values that a load from a variable on the stack can return: all that are stored exactly there. That takes that its
# address is used for nothing but loads and stores at constant places, and that no store touches only a part of it.
function stored_on_stack(pointers::ArgumentPointers, variable::LLVM.AllocaInst, at::Int, T::LLVMType)
    bytes(T) = Int(LLVM.abi_size(pointers.datalayout, T))
    values, addresses = LLVM.Value[], LLVM.Value[variable]
    while !isempty(addresses)
        address = pop!(addresses)
        for use in address.uses
            user = use.user
            if user isa LLVM.LoadInst || user isa LLVM.CallBase && marks_lifetime(user)
                continue
            elseif user isa Union{LLVM.BitCastInst,LLVM.AddrSpaceCastInst,LLVM.GetElementPtrInst} && constant_place(pointers, user) !== nothing
                push!(addresses, user)
            elseif user isa LLVM.StoreInst && user.operands[1] != address
                stored, (_, place) = user.operands[1], constant_place(pointers, address)
                (place + bytes(stored.value_type) <= at || at + bytes(T) <= place) && continue
                place == at && stored.value_type == T || return nothing
                push!(values, stored)
            else
                return nothing
            end
        end
    end
    return isempty(values) ? nothing : values
end

marks_lifetime(call::LLVM.CallBase) =
    call.called_operand isa LLVM.Function && startswith(call.called_operand.name, r"llvm\.(lifetime|dbg)\.")

# Is an index calculated from an address? Then it can be the way to another array.
function is_made_of_addresses(pointers::ArgumentPointers, index::LLVM.Value)
    seen, remaining = Set{FieldOf}(), FieldOf[(index, Int[])]
    also(values, path) = append!(remaining, [(v, path) for v in values])
    while !isempty(remaining)
        value, path = pop!(remaining)
        (value, path) in seen && continue
        push!(seen, (value, path))
        if value isa Union{LLVM.ConstantData,LLVM.ICmpInst,LLVM.FCmpInst} || value isa LLVM.Constant && LLVM.isnull(value)
            # (Numbers, vectors of them, `undef` and `poison`: constants that are made of nothing else. A comparison can't
            # tell a distance. That a choice or a branch depends on a bit of an address isn't looked at either. No compiler
            # puts an address together from such bits, but that is an assumption)
            continue
        elseif value isa LLVM.ConstantAggregate && isempty(path)
            also(value.operands, path)
        elseif value isa Union{LLVM.LoadInst,LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}
            place = constant_place(pointers, value.operands[1])
            if place === nothing
                holds_data(value.operands[1]) || return true
            elseif !(value isa LLVM.LoadInst)
                return true
            elseif first(place) isa LLVM.Argument
                has_address(pointers, place..., value.value_type, path) && return true
            else
                stored = isempty(path) ? stored_on_stack(pointers, place..., value.value_type) : nothing
                stored === nothing && return true
                also(stored, path)
            end
        elseif value isa LLVM.Argument && haskey(pointers.parameters, value)
            (last(pointers.parameters[value]) || has_address(pointers, value, 0, value.value_type, path)) && return true
        elseif value isa LLVM.Argument
            given = given_arguments(pointers, value)
            given === nothing && return true
            also(given, path)
        elseif value isa LLVM.ExtractValueInst
            also((value.operands[1],), [collect(Int, value.indices); path])
        elseif value isa LLVM.InsertValueInst
            at = collect(Int, value.indices)
            n = min(length(at), length(path))
            if at[1:n] != path[1:n]
                also((value.operands[1],), path)
            else
                length(at) <= length(path) || return true
                also((value.operands[2],), path[n+1:end])
            end
        elseif value isa LLVM.PHIInst
            also([first(incoming) for incoming in value.incoming], path)
        elseif value isa LLVM.SelectInst
            also(value.operands[2:3], path)
        elseif value isa LLVM.FreezeInst
            also((value.operands[1],), path)
        elseif value isa LLVM.CallBase && has_body(value.called_operand)
            also(returned_values(value.called_operand), path)
        elseif value isa LLVM.CallBase && only_loads_from_arrays(value.called_operand)
            # (what is in arrays is data, also if assembly loads it, like entries of a table with a hint for the cache)
            continue
        elseif value isa LLVM.CallBase && !isempty(path) && only_numbers(value.value_type) && only_computes(value)
            # (one of several results, like the quotients of divisions in assembly)
            also(value.arguments, Int[])
        elseif !isempty(path) || !(value isa LLVM.Instruction) || value.value_type isa LLVM.PointerType || value isa LLVM.PtrToIntInst ||
               value isa LLVM.CallBase && !only_computes(value)
            return true
        else
            also(value isa LLVM.CallBase ? value.arguments : value.operands, path)
        end
    end
    return false
end

# Is this assembly that does nothing but load from the memory of arrays? Then none of its results is an address that it was
# given, unless a result begins as one of the operands (a constraint that is a number), and the load doesn't happen.
function only_loads_from_arrays(assembly::LLVM.Value)
    assembly isa LLVM.InlineAsm || return false
    found = read_assembly(assembly)
    found === nothing && return false
    statements, constraints = found
    return !isempty(statements) && all(statement -> occursin(r"^ld\.global\.", opcode_in(statement)), statements) &&
           !any(constraint -> occursin(r"^\d+$", constraint), eachsplit(constraints, ','))
end

only_numbers(T::LLVMType) = T isa LLVM.StructType && all(field -> field isa Union{LLVM.IntegerType,LLVM.FloatingPointType}, T.elements)

# What is in arrays is data (see above), and so are constants. All other memory may hold an address that the kernel has put
# there itself, such as shared memory, or the parameters, which are in the space of constants on some devices.
function holds_data(address::LLVM.Value)
    address.value_type.addrspace == 1 && return true
    while address isa Union{LLVM.GetElementPtrInst,LLVM.BitCastInst,LLVM.AddrSpaceCastInst} ||
          address isa LLVM.ConstantExpr && LLVM.opcode(address) in (LLVM.API.LLVMGetElementPtr, LLVM.API.LLVMBitCast, LLVM.API.LLVMAddrSpaceCast)
        address = address.operands[1]
    end
    return address isa LLVM.GlobalVariable && address.constant
end

function has_address(pointers::ArgumentPointers, parameter::LLVM.Argument, offset::Int, T::LLVMType, path::Vector{Int})
    _, offsets, _ = pointers.parameters[parameter]
    F, inside = aggregate_offset(pointers.datalayout, T, path)
    start = offset + Int(inside)
    stop = start + Int(LLVM.abi_size(pointers.datalayout, F))
    return offsets === nothing || !(parameter in pointers.unchanged) ||
           any(at -> at < stop && start < at + sizeof(Int), offsets)
end

## what an instruction reads and writes

# Assembly is only understood if it is made of these. All else may reach memory, like copies that find an array by a
# descriptor of it.
const COMPUTING_IN_ASSEMBLY = r"^(mov|cvt|cvta|add|addc|sub|subc|mul|mul24|mad|mad24|madc|fma|div|rem|abs|neg|min|max|rcp|rsqrt|sqrt|sin|cos|tanh|lg2|ex2|copysign|testp|and|or|xor|not|cnot|lop3|shl|shr|shf|bfe|bfi|bfind|brev|popc|clz|fns|sad|dp2a|dp4a|set|setp|selp|slct|prmt|shfl|vote|match|activemask|bar|barrier|createpolicy|nanosleep|pragma|trap|exit|bra)(\.|$)"

# the statements of assembly without comments, or `nothing` if it can't be read. Behind them the constraints.
function read_assembly(assembly::LLVM.InlineAsm)
    text = match(r"asm (?:\w+ )*\"((?:[^\"\\]|\\.)*)\", \"([^\"]*)\"", string(assembly))
    text === nothing && return nothing
    code = replace(text[1], r"\\0[AaDd]" => "\n", r"\\09" => " ", "\\22" => "\"", "\\5C" => "\\")
    code = replace(code, r"//[^\n]*" => "", r"/\*.*?\*/"s => "")
    # (a label is only the place that a branch jumps to. In assembly it has a number of its own)
    code = replace(code, r"[\w$]*\$\{:uid\}\w*:(?!:)" => "")
    statements = filter!(!isempty, [String(strip(statement)) for statement in eachsplit(code, ';')])
    return statements, text[2]
end

# the instruction of a statement, without a condition in front of it
opcode_in(statement) = first(eachsplit(replace(statement, r"^@!?\S+\s+" => "")))

function computes_in_assembly(assembly::LLVM.InlineAsm)
    found = read_assembly(assembly)
    return found !== nothing && all(statement -> occursin(COMPUTING_IN_ASSEMBLY, opcode_in(statement)), first(found))
end

# does a call leave alone all memory that the program sees? (LLVM says of threads that wait for each other
# that this changes memory which isn't accessible)
function only_computes(call::LLVM.CallBase)
    call.called_operand isa LLVM.InlineAsm && return computes_in_assembly(call.called_operand)
    effects = LLVM.effective_memory_effects(call)
    return effects[:argmem] === :none && effects[:other] === :none
end

"""
    memory_accesses(inst::LLVM.Instruction)

What an instruction may do to memory that other kernels see: a vector of `(address, reads, writes)`, or a
string that says why that isn't known. Addresses that point to memory of the kernel's own are in it, too.
A call to a function with a body does nothing by itself: look at all `functions` of `ArgumentPointers`.
"""
function memory_accesses(inst::LLVM.Instruction)
    Access = Tuple{LLVM.Value,Bool,Bool}
    if inst isa LLVM.LoadInst
        return Access[(inst.operands[1], true, false)]
    elseif inst isa LLVM.StoreInst
        return Access[(inst.operands[2], false, true)]
    elseif inst isa Union{LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}
        return Access[(inst.operands[1], true, true)]
    elseif inst isa LLVM.CallBase
        callee = inst.called_operand
        callee isa LLVM.InlineAsm && return assembly_accesses(inst)
        name = callee isa LLVM.Function ? callee.name : ""
        if startswith(name, r"llvm\.mem(cpy|move)\.")
            return Access[(inst.arguments[1], false, true), (inst.arguments[2], true, false)]
        elseif startswith(name, "llvm.memset.")
            return Access[(inst.arguments[1], false, true)]
        elseif has_body(callee) || only_computes(inst) || startswith(name, r"llvm\.nvvm\.(barrier|bar\.|membar|fence)") || startswith(name, r"llvm\.(lifetime|assume|dbg|invariant|experimental\.noalias|trap|ubsantrap|debugtrap)\b")
            return Access[]
        end
        # an intrinsic that only touches memory through its pointer
        effects = LLVM.effective_memory_effects(inst)
        addresses = filter(value -> value.value_type isa LLVM.PointerType, collect(LLVM.Value, inst.arguments))
        if startswith(name, "llvm.nvvm.") && effects[:other] === :none && length(addresses) == 1
            return Access[(only(addresses), effects[:argmem] !== :write, effects[:argmem] !== :read)]
        end
        return "a call to $(isempty(name) ? "a function pointer" : name)"
    elseif inst isa LLVM.FenceInst || !(LLVM.may_read_from_memory(inst) || LLVM.may_write_to_memory(inst))
        return Access[]
    end
    return "an instruction of type $(typeof(inst))"
end

# assembly that is made of loads, stores and atomic operations with addresses among its operands
function assembly_accesses(call::LLVM.CallBase)
    found = read_assembly(call.called_operand)
    found === nothing && return "assembly that can't be read"
    statements, constraints = found
    outputs = count(startswith("="), eachsplit(constraints, ','))
    accesses = Tuple{LLVM.Value,Bool,Bool}[]
    for statement in statements
        opcode = opcode_in(statement)
        occursin(COMPUTING_IN_ASSEMBLY, opcode) && continue
        # (memory of the kernel's own)
        occursin(r"^(ld|st|atom|red)\.([\w:]+\.)*(shared|local|param|const)\b", opcode) && continue
        access = match(r"^(ld|st|atom|red)\.(?:[\w:]+\.)*?global\.[^\[]*\[\s*\$\{?(\d+)[^\]]*\]", replace(statement, r"^@!?\S+\s+" => ""))
        access === nothing && return "assembly with $opcode"
        operand = parse(Int, access[2]) - outputs + 1
        1 <= operand <= length(call.arguments) || return "assembly with an address of its own"
        push!(accesses, (call.arguments[operand], access[1] != "st", access[1] != "ld"))
    end
    return accesses
end
