# Kernel arguments with a value that is known when compiling
#
# A kernel gets its parameters, such as physical constants, in structures passed by reference. If
# the back-end package compiles a kernel for the values of some of them, exponents, divisors and
# branches that depend on them become constants. The argument itself stays part of the signature.

"""
    constant_arguments(job::CompilerJob)

The arguments of the kernel that are compile-time constants, as pairs of the argument's position
in `job.source.specTypes` and its value. A back-end that returns any must make the values part of
the compiler configuration, and only launch the kernel with these values.
"""
constant_arguments(@nospecialize(job::CompilerJob)) = ()

object_bytes(x) = (r = Ref(x); GC.@preserve r unsafe_copyto!(Vector{UInt8}(undef, sizeof(x)), 1,
                   unsafe_wrap(Array, Ptr{UInt8}(pointer_from_objref(r)), sizeof(x)), 1, sizeof(x)))

# Replace the references to constant arguments by references to constants in the module.
function fold_constant_arguments!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                                  entry::LLVM.Function; addrspace::Int)
    constants = constant_arguments(job)
    isempty(constants) && return false
    args = classify_arguments(job, entry.function_type)
    changed = false
    for (position, value) in constants
        arg = args[position]
        arg.typ === typeof(value) ||
            error("Constant argument $(arg.name) is a $(arg.typ), but its value a $(typeof(value))")
        # others are passed in registers, or not at all
        arg.cc == BITS_REF || continue
        parameter = entry.parameters[arg.idx]
        data = ConstantDataArray(object_bytes(value))
        gv = GlobalVariable(mod, data.value_type, "constant_$(arg.name)", addrspace)
        gv.initializer = data
        gv.constant = true
        gv.linkage = LLVM.Linkage.Private
        gv.unnamed_addr = LLVM.UnnamedAddr.Global
        gv.alignment = max(16, Base.datatype_alignment(arg.typ))
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_begin(first(entry.blocks)))
            space = parameter.value_type.addrspace
            pointer = addrspacecast!(builder, gv, LLVM.PointerType(data.value_type, space))
            replace_uses!(parameter, bitcast!(builder, pointer, parameter.value_type))
        end
        changed = true
    end
    return changed
end
