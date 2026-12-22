# work-item ids that are the same across a wavefront
#
# Work-items are numbered along x first, and consecutive ones form a wavefront. If the extent of
# a workgroup along x is a multiple of the wavefront size, all work-items of a wavefront thus have
# the same ids along y and z, and what is computed from these can use scalar registers. ptxas
# knows this about kernels with `.reqntid`, but LLVM's AMDGPU back-end treats every work-item id
# as different, so tell it by reading them from the first lane.

function wavefront_size(target::GCNCompilerTarget)
    occursin("+wavefrontsize64", target.features) && return 64
    occursin("+wavefrontsize32", target.features) && return 32
    # GFX10 introduced wavefronts of 32 work-items, which has been the default since
    generation = match(r"^gfx(\d+?)(\w\w$|-)", target.dev_isa)
    return generation !== nothing && parse(Int, generation[1]) >= 10 ? 32 : 64
end

function read_uniform_ids!(@nospecialize(job::CompilerJob{GCNCompilerTarget}), entry::LLVM.Function)
    target = job.config.target
    is_enabled(target, "F57") || return
    # these only describe the shape of the workgroups if they are given for every dimension
    shape = target.minthreads
    shape isa Tuple && shape == target.maxthreads || return
    size = wavefront_size(target)

    mod = entry.parent
    @dispose builder=IRBuilder() begin
        for (dim, stride) in (("y", shape[1]), ("z", prod(shape[1:min(end, 2)])))
            stride % size == 0 || continue
            haskey(mod.functions, "llvm.amdgcn.workitem.id.$dim") || continue
            id = mod.functions["llvm.amdgcn.workitem.id.$dim"]
            T = LLVM.Int32Type()
            read = Intrinsic("llvm.amdgcn.readfirstlane")
            overloads = LLVM.version() >= v"19" ? [T] : LLVMType[]
            f = LLVM.Function(mod, read, overloads)
            for use in collect(id.uses)
                call = use.user
                call isa LLVM.CallInst && call.parent.parent == entry || continue
                position!(builder, LLVM.after_def(call))
                first_lane = call!(builder, f.function_type, f, [call])
                replace_uses!(call, first_lane)
                # (which includes the operand of the new call)
                first_lane.operands[1] = call
            end
        end
    end
    return
end
