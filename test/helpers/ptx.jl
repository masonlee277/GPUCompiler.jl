module PTX

using ..GPUCompiler
import GPUToolbox
import LLVM
import NVVM
import ..TestRuntime

struct CompilerParams <: AbstractCompilerParams
    patch::Bool
    exception_sites::Bool
    opaque_strings::Bool
    alias_classes::Any
    invariant_loads::Any
    streaming_stores::Any
    l2_256b_loads::Any
    argument_reach::Any
    small_integers::Any
    same_pointers::Any
    CompilerParams(patch::Bool=false, exception_sites::Bool=false,
                   opaque_strings::Bool=false, alias_classes=nothing,
                   invariant_loads=false, streaming_stores=false,
                   l2_256b_loads=false, argument_reach=nothing, small_integers=nothing,
                   same_pointers=nothing) =
        new(patch, exception_sites, opaque_strings, alias_classes,
            invariant_loads, streaming_stores, l2_256b_loads, argument_reach,
            small_integers, same_pointers)
end

PTXCompilerJob = CompilerJob{PTXCompilerTarget,CompilerParams}

GPUCompiler.kernel_argument_alias_classes(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.alias_classes
GPUCompiler.kernel_argument_same_pointers(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.same_pointers
GPUCompiler.kernel_argument_invariant_loads(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.invariant_loads
GPUCompiler.kernel_argument_streaming_stores(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.streaming_stores
GPUCompiler.kernel_argument_l2_256b_loads(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.l2_256b_loads
GPUCompiler.kernel_argument_reach(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.argument_reach
GPUCompiler.kernel_argument_small_integers(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.small_integers

# the NVVM back-end needs libNVVM from CUDA 13.5+. jobs target Blackwell (sm_100) by
# default, for which libNVVM reads current bitcode without `-nvvm-latest`.
nvvm_available() = NVVM.is_available() && NVVM.toolkit_version() >= v"13.5"
default_cap(backend) = backend === :nvvm ? v"10.0" : v"7.0"

GPUCompiler.uses_exception_sites(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.exception_sites

# `patch=true` keeps relocations symbolic (as CUDA.jl does); plain jobs resolve them in IR.
GPUCompiler.relocation_lowering(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.patch ? :patch : :bake

# `opaque_strings=true` lets code pass String constants along (as a back-end that hands them
# back to the host would)
GPUCompiler.is_opaque_constant(@nospecialize(job::PTXCompilerJob), @nospecialize(value)) =
    job.config.params.opaque_strings && value isa String

struct PTXKernelState
    data::Int64
end
GPUCompiler.kernel_state_type(@nospecialize(job::PTXCompilerJob)) = PTXKernelState
@inline @generated kernel_state() = GPUCompiler.kernel_state_value(PTXKernelState)

# a version of the test runtime that has some side effects, loading the kernel state
# (so that we can test if kernel state arguments are appropriately optimized away)
module PTXTestRuntime
    using ..GPUCompiler
    import ..PTXKernelState

    function signal_exception()
        kernel_state()
        return
    end

    # loads the kernel state too, and stores the id where tests can find it in the IR
    import ..kernel_state as get_kernel_state
    function exception_site(id)
        unsafe_store!(reinterpret(Ptr{Int32}, get_kernel_state().data), id)
        return
    end

    # dummy methods
    # HACK: if malloc returns 0 or traps, all calling functions (like jl_box_*)
    #       get reduced to a trap, which really messes with our test suite.
    malloc(sz) = Ptr{Cvoid}(Int(0xDEADBEEF))
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end
GPUCompiler.runtime_module(::PTXCompilerJob) = PTXTestRuntime

function create_job(@nospecialize(func), @nospecialize(types);
                    backend=:nvptx, cap=default_cap(backend), ptx=v"6.0",
                    feature_set=:baseline,
                    minthreads=nothing, maxthreads=nothing,
                    blocks_per_sm=nothing, maxregs=nothing,
                    clustersize=nothing,
                    fastmath=false, ftz=fastmath, prec_div=(fastmath ? 0 : 2),
                    prec_sqrt=!fastmath, fma_contraction=true, fuse_products=true, lsr=true,
                    shared_recip=:none, system_atomics=true,
                    inline_helpers=false, target_aware_tm=true, llvmgpu_mid_o3=true,
                    math_diet=:none, cold_outline=:none,
                    dual_scalar_slp=false, sparse_warp=:none,
                    target_debuginfo::Bool=false,
                    patch::Bool=false,
                    exception_sites::Bool=false, opaque_strings::Bool=false,
                    alias_classes=nothing, invariant_loads=false,
                    streaming_stores=false, l2_256b_loads=false, argument_reach=nothing,
                    small_integers=nothing, same_pointers=nothing,
                    disable=GPUCompiler.default_disabled(), kwargs...)
    config_kwargs, kwargs = GPUToolbox.partition_kwargs(kwargs, GPUCompiler.CONFIG_KWARGS)
    source = methodinstance(typeof(func), Base.to_tuple_type(types), Base.get_world_counter())
    target = PTXCompilerTarget(; cap, ptx, feature_set, backend,
                                 minthreads, maxthreads, blocks_per_sm, maxregs,
                                 clustersize,
                                 fastmath, ftz, prec_div, prec_sqrt,
                                 fma_contraction, fuse_products, lsr, shared_recip, system_atomics,
                                 inline_helpers, target_aware_tm, llvmgpu_mid_o3,
                                 math_diet, cold_outline, dual_scalar_slp, sparse_warp, disable,
                                 # `debuginfo` is the reflection keyword (`code_llvm`)
                                 debuginfo=target_debuginfo)
    params = CompilerParams(patch, exception_sites, opaque_strings, alias_classes,
                            invariant_loads, streaming_stores, l2_256b_loads, argument_reach,
                            small_integers, same_pointers)
    config = CompilerConfig(target, params; kernel=false, config_kwargs...)
    CompilerJob(source, config), kwargs
end

function code_typed(@nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_typed(job; kwargs...)
end

function code_warntype(io::IO, @nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_warntype(io, job; kwargs...)
end

function code_llvm(io::IO, @nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_llvm(io, job; kwargs...)
end

function code_native(io::IO, @nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_native(io, job; kwargs...)
end

# aliases without ::IO argument
for method in (:code_warntype, :code_llvm, :code_native)
    method = Symbol("$(method)")
    @eval begin
        $method(@nospecialize(func), @nospecialize(types); kwargs...) =
            $method(stdout, func, types; kwargs...)
    end
end

# simulates codegen for a kernel function: validates by default. Returns the assembly and
# the metadata without the IR (and its entry function), which only lives as long as the
# context, and is disposed of here.
function code_execution(@nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kernel=true, kwargs...)
    JuliaContext() do ctx
        asm, meta = GPUCompiler.compile(:asm, job; kwargs...)
        LLVM.dispose(meta.ir)
        asm, Base.structdiff(meta, NamedTuple{(:ir, :entry)})
    end
end

end
