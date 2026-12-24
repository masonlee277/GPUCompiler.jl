# where the pointers of a kernel come from
#
# Some facts about the arguments of a kernel are only known when it is launched, such as which of its arrays
# share memory. To use them, or to tell what a kernel reads and writes, one has to know which argument an
# address was derived from. A wrong answer gives wrong results, so every value is one of three things:
#
# - derived from pointers in the arguments: a set of them, that may be too large, but lacks none
# - certainly not a pointer: the empty set
# - unknown: `nothing`
#
# A number that was loaded from memory other than the parameters may be an address, if it is large enough. As an
# index it does no harm: `getelementptr` makes a pointer that may only reach what its first operand points to,
# whatever the index is. In other sums it makes the result unknown. The difference of two pointers is unknown, and so is what it is added to: `a + (b - a)` is `b`.

# a pointer in the arguments: the LLVM parameter, and the offset in bytes
const PointerSet = Set{Tuple{Int,Int}}
const NO_POINTER = PointerSet()
# memory that belongs to the kernel, or never changes: the stack, shared memory, and constants
const OWN_MEMORY = PointerSet(((0, 0),))
# a number that was loaded from memory, and may be the address of anything
const LOADED_NUMBER = PointerSet(((-1, 0),))
# any other number that is large enough for an address. In a sum with a pointer it is an offset. But where a value is one of several
# (a choice, a loop, a function that is called twice), it may be the address itself: `cond ? a : address` isn't always `a`
const PLAIN_NUMBER = PointerSet(((-2, 0),))
is_number(set::PointerSet) = all(((parameter, _),) -> parameter < 0, set)
# a set as the operand of a sum
as_offset(set) = set == PLAIN_NUMBER ? NO_POINTER : set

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

const Parameters = Dict{LLVM.Argument,Tuple{Int,Union{Nothing,Vector{Int}},Bool}}

# An address in the memory of a parameter: that one, and the offsets that it may have, or `missing` if one isn't constant
const ParameterAddress = Tuple{LLVM.Argument,Union{Missing,Vector{Int}}}
const MOST_OFFSETS = 16

struct ArgumentPointers
    datalayout::LLVM.DataLayout
    # the number of each parameter of the kernel, where it has pointers, and whether the code gets its address
    parameters::Parameters
    # the kernel, and the functions with a body that it reaches
    functions::Vector{LLVM.Function}
    values::Dict{LLVM.Value,Union{Nothing,PointerSet}}
    # what these functions are called with, if that is an address in a parameter
    addresses::Dict{LLVM.Argument,Union{Nothing,ParameterAddress}}
end

ArgumentPointers(datalayout::LLVM.DataLayout, parameters::Parameters, f::LLVM.Function) =
    trace!(ArgumentPointers(datalayout, parameters, [f], Dict(), Dict()))

"""
    ArgumentPointers(job::CompilerJob, f::LLVM.Function; post_optimization=false)

Trace all values of the kernel `f` back to the pointers in its arguments, see [`pointers_of`](@ref).
`post_optimization` is for code that has the state of the kernel as its first parameter.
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

# Loops hand values back to where they began, and functions are called from several places, so go on until
# nothing changes. A set only grows, and what is unknown stays unknown, so that ends.
function trace!(pointers::ArgumentPointers)
    changed = true
    while changed
        changed = false
        # (calls add functions to the list)
        for f in pointers.functions, bb in f.blocks, inst in bb.instructions
            if inst isa LLVM.CallBase && has_body(inst.called_operand)
                changed |= pass_arguments!(pointers, inst)
            end
            now = trace(pointers, inst)
            now === missing || (changed |= note!(pointers, inst, now))
        end
    end
    return pointers
end

function note!(pointers::ArgumentPointers, value::LLVM.Value, now)
    before = get(pointers.values, value, NO_POINTER)
    after = before === nothing || now === nothing ? nothing : issubset(now, before) ? before : union(before, now)
    known = haskey(pointers.values, value)
    pointers.values[value] = after
    return !known || after !== before
end

function one_of_both(a, b)
    (a === missing || b === missing) && return missing
    offsets = sort!(union(a, b))
    return length(offsets) <= MOST_OFFSETS ? offsets : missing
end

has_body(callee) = callee isa LLVM.Function && !isdeclaration(callee)

function pass_arguments!(pointers::ArgumentPointers, call::LLVM.CallBase)
    callee = call.called_operand
    changed = !(callee in pointers.functions)
    changed && push!(pointers.functions, callee)
    for (parameter, value) in zip(callee.parameters, call.arguments)
        is_seen(pointers, value) || continue
        changed |= note!(pointers, parameter, known_pointers(pointers, value))
        now = parameter_address(pointers, value)
        before = get(pointers.addresses, parameter, now)
        # (another place in the same parameter, or somewhere else)
        after = before === nothing || now === nothing || first(before) != first(now) ? nothing : (first(now), one_of_both(last(before), last(now)))
        changed |= !haskey(pointers.addresses, parameter) || !isequal(before, after)
        pointers.addresses[parameter] = after
    end
    return changed
end

"""
    pointers_of(pointers::ArgumentPointers, value::LLVM.Value)

The pointers in the arguments that `value` may have been derived from, as pairs of an LLVM parameter and an
offset in bytes. The set may be too large, but it lacks none: it is empty if `value` certainly isn't derived
from a pointer, and `nothing` if that isn't known, such as for addresses that were loaded from arrays, and for
instructions that a pass has added since.
`(0, 0)` stands for memory of the kernel's own, and for constants.
"""
function pointers_of(pointers::ArgumentPointers, value::LLVM.Value)
    found = as_offset(known_pointers(pointers, value, nothing))
    return found === nothing || any(((parameter, _),) -> parameter < 0, found) ? nothing : found
end

"""
    pointer_origin(pointers::ArgumentPointers, value::LLVM.Value)

The one pointer in the arguments that `value` was derived from, as an LLVM parameter and an offset in bytes, or
`nothing` if it may be another one, too.
"""
function pointer_origin(pointers::ArgumentPointers, value::LLVM.Value)
    found = pointers_of(pointers, value)
    return found === nothing || length(found) != 1 || found == OWN_MEMORY ? nothing : only(found)
end

# (`unseen` is the answer for an instruction that hasn't been traced)
function known_pointers(pointers::ArgumentPointers, value::LLVM.Value, unseen=NO_POINTER)
    if value isa LLVM.Argument && !haskey(pointers.parameters, value)
        return get(pointers.values, value, nothing)
    elseif value isa LLVM.Argument
        # (the address of a parameter is only good for reading it, see `parameter_address`)
        return last(pointers.parameters[value]) ? nothing : loaded_pointers(pointers, (value, [0]), value.value_type)
    elseif value isa LLVM.GlobalVariable
        return value.value_type.addrspace in (3, 4, 5) || value.constant ? OWN_MEMORY : nothing
    elseif value isa LLVM.ConstantExpr
        return number_if_empty(union_of([known_pointers(pointers, operand, unseen) for operand in value.operands]), value.value_type)
    elseif value isa Union{LLVM.Function,LLVM.InlineAsm}
        return nothing
    elseif value isa LLVM.Constant
        # (zero, nothing and what isn't defined are no addresses. Any other number may be one)
        return value isa Union{LLVM.UndefValue,LLVM.PoisonValue} || LLVM.isnull(value) ? NO_POINTER : number_if_empty(NO_POINTER, value.value_type)
    end
    return get(pointers.values, value, unseen)
end

union_of(sets) = any(isnothing, sets) ? nothing : reduce(union, sets; init=NO_POINTER)

could_be_pointer(T::LLVMType) =
    T isa LLVM.IntegerType ? T.width > 32 :         # (the upper bits of an address are zero, so it fits into fewer than 64)
    T isa Union{LLVM.VectorType,LLVM.ArrayType} ? could_be_pointer(T.element_type) :
    T isa LLVM.StructType ? any(could_be_pointer, T.elements) :
    !(T isa Union{LLVM.FloatingPointType,LLVM.VoidType})

function parameter_address(pointers::ArgumentPointers, address::LLVM.Value)::Union{Nothing,ParameterAddress}
    offset = 0
    while true
        if address isa LLVM.Argument
            haskey(pointers.parameters, address) && return last(pointers.parameters[address]) ? (address, offset === missing ? missing : [offset]) : nothing
            given = get(pointers.addresses, address, nothing)
            return given === nothing ? nothing : (first(given), offset === missing || last(given) === missing ? missing : last(given) .+ offset)
        elseif address isa LLVM.GetElementPtrInst
            constant = LLVM.constant_offset(address, pointers.datalayout)
            offset = constant === nothing ? missing : offset + Int(constant)
            address = address.operands[1]
        elseif address isa Union{LLVM.BitCastInst,LLVM.AddrSpaceCastInst}
            address = address.operands[1]
        else
            return nothing
        end
    end
end

# the pointers that a load from a parameter may have loaded, also only half of them, and whether there are numbers beside them
function loaded_pointers(pointers::ArgumentPointers, (parameter, places)::ParameterAddress, T::LLVMType)
    number, offsets, _ = pointers.parameters[parameter]
    offsets === nothing && return nothing
    # (anywhere in the parameter there may be numbers, too)
    places === missing && return union(PLAIN_NUMBER, PointerSet((number, at) for at in offsets))
    return union_of([loaded_pointers(pointers, number, offsets, place, T) for place in places])
end

function loaded_pointers(pointers::ArgumentPointers, number::Int, offsets::Vector{Int}, offset::Int, T::LLVMType)
    bytes = Int(LLVM.abi_size(pointers.datalayout, T))
    found = PointerSet((number, at) for at in offsets if at < offset + bytes && offset < at + sizeof(Int))
    return all(in(offsets), address_places(pointers.datalayout, T, offset)) ? found : union(found, PLAIN_NUMBER)
end

# where a value of type `T` has room for an address, if it lies at `offset`
address_places(dl::LLVM.DataLayout, T::LLVMType, offset::Int) = find_places!(Int[], dl, T, offset)
function find_places!(places, dl, T::LLVMType, offset::Int)
    if T isa LLVM.IntegerType
        T.width > 32 && append!(places, offset .+ sizeof(Int) .* (0:cld(T.width, 8 * sizeof(Int))-1))
    elseif T isa LLVM.PointerType
        push!(places, offset)
    elseif T isa Union{LLVM.VectorType,LLVM.ArrayType} && could_be_pointer(T.element_type)
        stride = Int(LLVM.abi_size(dl, T.element_type))
        foreach(i -> find_places!(places, dl, T.element_type, offset + i * stride), 0:Int(T.length)-1)
    elseif T isa LLVM.StructType
        foreach(((i, F),) -> find_places!(places, dl, F, offset + Int(last(aggregate_offset(dl, T, (i - 1,))))), enumerate(T.elements))
    end
    return places
end

number_if_empty(set, T::LLVMType) = set !== nothing && isempty(set) && could_be_pointer(T) ? PLAIN_NUMBER : set

# one step: where an instruction has its value from, if the others are right
# (`missing`: what it needs hasn't been looked at yet. That says nothing about it, and mustn't be taken for a number)
function trace(pointers::ArgumentPointers, inst::LLVM.Instruction)
    ways = inst isa LLVM.PHIInst ? [first(incoming) for incoming in inst.incoming] :
           inst isa LLVM.CallBase && has_body(inst.called_operand) ? returned_values(inst.called_operand) : nothing
    ready = ways === nothing ? all(value -> is_seen(pointers, value), inst.operands) :
            isempty(ways) || any(value -> is_seen(pointers, value), ways)
    ready || return missing
    found = trace_step(pointers, inst)
    return hands_on(inst) ? found : number_if_empty(found, inst.value_type)
end

hands_on(inst) = inst isa Union{LLVM.PHIInst,LLVM.SelectInst,LLVM.ExtractValueInst,LLVM.InsertValueInst,LLVM.ExtractElementInst,
                                LLVM.InsertElementInst,LLVM.ShuffleVectorInst} || inst isa LLVM.CallBase && has_body(inst.called_operand)

is_seen(pointers::ArgumentPointers, value) =
    !(value isa LLVM.Instruction || value isa LLVM.Argument && !haskey(pointers.parameters, value)) || haskey(pointers.values, value)

# one of several values, of those that have been looked at
one_of(pointers::ArgumentPointers, values) =
    union_of([known_pointers(pointers, value) for value in values if is_seen(pointers, value)])

function trace_step(pointers::ArgumentPointers, inst::LLVM.Instruction)
    T = inst.value_type
    T isa Union{LLVM.FloatingPointType,LLVM.VoidType} && return NO_POINTER
    T isa LLVM.IntegerType && T.width == 1 && return NO_POINTER
    if inst isa LLVM.LoadInst
        from = parameter_address(pointers, inst.operands[1])
        from === nothing || return loaded_pointers(pointers, from, T)
        # what an array holds may be the address of another one
        return could_be_pointer(T) ? LOADED_NUMBER : NO_POINTER
    elseif inst isa LLVM.AllocaInst
        return OWN_MEMORY
    elseif inst isa LLVM.PHIInst
        return one_of(pointers, [first(incoming) for incoming in inst.incoming])
    elseif inst isa LLVM.SelectInst
        return one_of(pointers, inst.operands[2:3])
    elseif inst isa Union{LLVM.AtomicRMWInst,LLVM.AtomicCmpXchgInst}
        return could_be_pointer(T) ? LOADED_NUMBER : NO_POINTER
    elseif inst isa LLVM.CallBase
        has_body(inst.called_operand) && return one_of(pointers, returned_values(inst.called_operand))
        could_be_pointer(T) || return NO_POINTER
        given = union_of([as_offset(known_pointers(pointers, value)) for value in inst.arguments])
        return given !== nothing && isempty(given) && only_computes(inst) ? NO_POINTER : nothing
    end

    if inst isa LLVM.ExtractValueInst
        aggregate = known_pointers(pointers, inst.operands[1])
        return aggregate === nothing ? nothing : extracted_pointers(pointers, inst, aggregate)
    elseif inst isa LLVM.ExtractElementInst
        return known_pointers(pointers, inst.operands[1])
    elseif inst isa Union{LLVM.InsertValueInst,LLVM.InsertElementInst,LLVM.ShuffleVectorInst}
        # (behind these two stands which element it is)
        return union_of([known_pointers(pointers, value) for value in inst.operands[1:2]])
    end

    operands = [as_offset(known_pointers(pointers, value)) for value in inst.operands]
    any(isnothing, operands) && return nothing
    derived = findall(!isempty, operands)
    if isempty(derived)
        # (the bits of another type may have been loaded from an array)
        inst isa LLVM.BitCastInst && could_be_pointer(T) || return NO_POINTER
        return inst.operands[1].value_type isa Union{LLVM.PointerType,LLVM.IntegerType} ? NO_POINTER : LOADED_NUMBER
    elseif inst isa LLVM.GetElementPtrInst
        return all(is_number, operands[2:end]) ? operands[1] : nothing
    elseif all(is_number, operands)
        # (what is too small for an address isn't one)
        return could_be_pointer(T) ? LOADED_NUMBER : NO_POINTER
    elseif inst isa LLVM.SubInst
        return derived == [1] ? operands[1] : nothing
    elseif inst isa Union{LLVM.AddInst,LLVM.OrInst,LLVM.AndInst}
        return length(derived) == 1 ? operands[only(derived)] : nothing
    elseif inst isa Union{LLVM.BitCastInst,LLVM.AddrSpaceCastInst,LLVM.PtrToIntInst,LLVM.IntToPtrInst,LLVM.FreezeInst,
                          LLVM.TruncInst,LLVM.ZExtInst,LLVM.SExtInst}
        return operands[1]
    end
    return nothing
end

returned_values(f::LLVM.Function) =
    [only(inst.operands) for bb in f.blocks for inst in bb.instructions if inst isa LLVM.RetInst && !isempty(inst.operands)]

# a field of a parameter that is passed by value, or else any pointer of the aggregate
function extracted_pointers(pointers::ArgumentPointers, inst::LLVM.ExtractValueInst, all::PointerSet)
    offset, value = 0, inst
    while value isa Union{LLVM.ExtractValueInst,LLVM.FreezeInst}
        aggregate = value.operands[1]
        value isa LLVM.ExtractValueInst && (offset += last(aggregate_offset(pointers.datalayout, aggregate.value_type, value.indices)))
        value = aggregate
    end
    value isa LLVM.Argument && haskey(pointers.parameters, value) && !last(pointers.parameters[value]) || return all
    return loaded_pointers(pointers, (value, [offset]), inst.value_type)
end

## what an instruction reads and writes

# Assembly is only understood if it is made of these. All else may reach memory, like copies that find an array by a
# descriptor of it.
const COMPUTING_IN_ASSEMBLY = r"^(mov|cvt|cvta|add|addc|sub|subc|mul|mul24|mad|mad24|madc|fma|div|rem|abs|neg|min|max|rcp|rsqrt|sqrt|sin|cos|tanh|lg2|ex2|copysign|testp|and|or|xor|not|cnot|lop3|shl|shr|shf|bfe|bfi|bfind|brev|popc|clz|fns|sad|dp2a|dp4a|set|setp|selp|slct|prmt|shfl|vote|match|activemask|bar|barrier|createpolicy|nanosleep|pragma|trap|exit)(\.|$)"

# the statements of assembly without comments, or `nothing` if it can't be read. Behind them the constraints.
function read_assembly(assembly::LLVM.InlineAsm)
    text = match(r"asm (?:\w+ )*\"((?:[^\"\\]|\\.)*)\", \"([^\"]*)\"", string(assembly))
    text === nothing && return nothing
    code = replace(text[1], r"\\0[AaDd]" => "\n", r"\\09" => " ", "\\22" => "\"", "\\5C" => "\\")
    code = replace(code, r"//[^\n]*" => "", r"/\*.*?\*/"s => "")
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
