# implementation of the GPUCompiler interfaces for generating PTX code

const NVPTX_LLVM_Backend_jll =
    LazyModule("NVPTX_LLVM_Backend_jll",
               UUID("ef6e0fe3-e6ef-59c0-bde6-4989574699e0"))
const NVVM =
    LazyModule("NVVM",
               UUID("423072a2-8eda-41a8-b560-ab106c23935b"))
const LLVMGPU_jll =
    LazyModule("LLVMGPU_jll",
               UUID("a5c41ef1-0fc2-5e62-838b-0d6f5f7d5115"))


## target

export PTXCompilerTarget, CGridConstant, grid_constant_pointer

"""
    CGridConstant{T}

Wrapper marking a CUDA kernel parameter as `__grid_constant__` (`.param .align 64 .b8`),
preserving `byval` parameter-space residency without copying to thread-local memory.
Required for Hopper/Blackwell TMA descriptors (`CUtensorMap`).
"""
struct CGridConstant{T}
    val::T
end

@noinline function grid_constant_pointer(x::CGridConstant{T})::UInt64 where {T}
    # Lowered in `lower_grid_constant_pointers!` (in `finish_ir!`) to `ptrtoint`
    # of the kernel's `byval align(64) readonly "nvvm.grid_constant"` parameter.
    Base.donotdelete(x)
    return Base.llvmcall(
        ("""declare i64 @gpucompiler.grid_constant.placeholder()
            define i64 @entry() {
                %r = call i64 @gpucompiler.grid_constant.placeholder()
                ret i64 %r
            }""", "entry"), UInt64, Tuple{})
end

Base.@kwdef struct PTXCompilerTarget <: AbstractCompilerTarget
    cap::VersionNumber
    ptx::VersionNumber = v"6.0" # for compatibility with older versions of CUDA.jl

    # subtarget feature set, selecting the suffix on the LLVM CPU name (and `.target`):
    #   :baseline (no suffix)   - forward-compatible (sm_X for any sm_Y >= X)
    #   :family   ('f' suffix)  - same-major-family-portable; gates 'f'-tier intrinsics
    #   :arch     ('a' suffix)  - locked to one exact CC; unlocks all arch-accel intrinsics
    feature_set::Symbol = :baseline

    # the back-end generating PTX from the optimized LLVM IR:
    #   :nvptx  - LLVM's NVPTX back-end
    #   :nvvm   - NVIDIA's libNVVM from CUDA 13.5 or later, through NVVM.jl, which has to
    #             be loaded (before freezing a `compiler_world`). libNVVM emits its newest PTX ISA, so `ptx` only gates the
    #             features the IR uses. It also generates LTO-IR as object code
    #             (`compile(:obj, job)`). nvJitLink links it as a whole program, so
    #             kernels are kept in `llvm.used`. LTO-IR for architectures before
    #             Blackwell (sm_100) uses libNVVM's `-nvvm-latest` reader, which
    #             nvJitLink then has to be passed as well.
    backend::Symbol = :nvptx

    # codegen quirks
    ## can we emit debug info in the PTX assembly?
    debuginfo::Bool = false

    # optional properties
    minthreads::Union{Nothing,Int,NTuple{<:Any,Int}} = nothing
    maxthreads::Union{Nothing,Int,NTuple{<:Any,Int}} = nothing
    blocks_per_sm::Union{Nothing,Int} = nothing
    maxregs::Union{Nothing,Int} = nothing
    clustersize::Union{Nothing,Int,NTuple{<:Any,Int}} = nothing

    fastmath::Bool = Base.JLOptions().fast_math == 1
    # Decoupled FP32 controls (independent of monolithic fastmath):
    #   ftz:       flush f32 denormals to zero (0.5-ULP IEEE on all normal floats)
    #   prec_div:  2 = IEEE div.rn.f32, 1 = div.full.f32 (NO .ftz, <=2 ULP),
    #              0 = div.approx.f32 (NO .ftz, the same but 0 for divisors above 2^126);
    #              `fastmath` has divisions of its own
    #   prec_sqrt: true = IEEE sqrt.rn(.ftz).f32, false = sqrt.approx
    ftz::Bool = fastmath
    prec_div::Int = fastmath ? 0 : 2
    prec_sqrt::Bool = !fastmath

    # may the back-end contract any multiply-add pair into a fused multiply-add, as nvcc
    # does? if not, only operations the IR marks contractable (`muladd`, `@fastmath`) are
    # fused, as on the CPU, so results can match the CPU's bit for bit.
    fma_contraction::Bool = true

    # are products fused before any optimization (see `fuse_products!`)? if so, the back-end
    # rounds all other operations explicitly, whatever `fma_contraction` is.
    fuse_products::Bool = !("F95" in strip.(split(get(ENV, "AEOLUS_INFRA_DISABLE", ""), ',')))

    # Per-module LoopStrengthReduce toggle (lsr=false avoids counter-productive unrolling
    # of loops that carry values from one iteration to the next)
    lsr::Bool = true

    # Shared-divisor reciprocal CSE pass:
    #   :none                 - disabled (default)
    #   :div_rn               - 1x IEEE `div.rn.f32(1.0, d)` + Kx fmul (same-BB count >= 2)
    #   :rcp_2nr              - 1x branchless `rcp.approx.f32(d)` + 2x NR FMA + Kx fmul (0 FCHK)
    #   :rcp_2nr_markstein    - 1x `rcp.approx.f32(d)` + 2x NR FMA + Kx Markstein residual FMA (0 FCHK)
    #   :rcp_2nr_all          - `:rcp_2nr` across shared + single-use f32 fdivs
    #   :rcp_2nr_markstein_all - `:rcp_2nr_markstein` across shared + single-use f32 fdivs
    shared_recip::Symbol = :none

    # Middle-end optimization toggles (opt-in `inline_helpers` enables `cgscc(inline)` + `ADCEPass`)
    inline_helpers::Bool = false
    target_aware_tm::Bool = true
    llvmgpu_mid_o3::Bool = true

    # Transcendental diet, cold-region outlining, dual-scalar SLP, and sparse warp dispatch IR passes:
    #   math_diet:       :none | :exact_0ulp | :divfull_2ulp | :recip_cse_2ulp |
    #                    :fast_trans | :sfu_diet | :sfu_diet_keep_pow
    #   cold_outline:    :none | :body | :sese | :body_and_sese
    #   dual_scalar_slp: true enables twin-diamond merge + isomorphic <2 x float> packing
    #   sparse_warp:     :none | :bitmask_1bit | :bytemask_1byte | :column_1bit
    math_diet::Symbol = :none

    # what the accuracies are that calculations name (`with_accuracy`), `name => MathOptions` for each. `()`: the
    # options of the kernel hold for all of it. `nothing`: not known, and an error if there are such calculations
    accuracies::Union{Nothing,Tuple{Vararg{Pair{Symbol,<:Any}}}} = nothing
    cold_outline::Symbol = :none
    dual_scalar_slp::Bool = false
    sparse_warp::Symbol = :none

    # can system-scope atomics be used? the ISA supports them from sm_60 on (which
    # `validate_ir` checks separately), but some platforms reject them, e.g. Pascal GPUs
    # under Windows, or Tegra GPUs before sm_72.
    system_atomics::Bool = true

    # optional optimizations to leave out, see `is_enabled`
    disable::String = default_disabled()

    # deprecated; remove with next major version
    exitable::Union{Nothing,Bool} = nothing
    unreachable::Union{Nothing,Bool} = nothing
end

function Base.hash(target::PTXCompilerTarget, h::UInt)
    h = hash(target.cap, h)
    h = hash(target.ptx, h)
    h = hash(target.feature_set, h)
    h = hash(target.backend, h)

    h = hash(target.debuginfo, h)

    h = hash(target.minthreads, h)
    h = hash(target.maxthreads, h)
    h = hash(target.blocks_per_sm, h)
    h = hash(target.maxregs, h)
    h = hash(target.clustersize, h)
    h = hash(target.fastmath, h)
    h = hash(target.ftz, h)
    h = hash(target.prec_div, h)
    h = hash(target.prec_sqrt, h)
    h = hash(target.fma_contraction, h)
    h = hash(target.fuse_products, h)
    h = hash(target.lsr, h)
    h = hash(target.shared_recip, h)
    h = hash(target.inline_helpers, h)
    h = hash(target.target_aware_tm, h)
    h = hash(target.llvmgpu_mid_o3, h)
    h = hash(target.math_diet, h)
    h = hash(target.accuracies, h)
    h = hash(target.cold_outline, h)
    h = hash(target.dual_scalar_slp, h)
    h = hash(target.sparse_warp, h)
    h = hash(target.system_atomics, h)
    h = hash(target.disable, h)

    h
end

# format the LLVM CPU / PTX `.target` name for this target
function cpu_name(target::PTXCompilerTarget)
    suffix = target.feature_set === :arch    ? "a" :
             target.feature_set === :family  ? "f" :
             target.feature_set === :baseline ? "" :
             error("PTXCompilerTarget.feature_set must be one of :baseline, :family, :arch; got $(repr(target.feature_set))")
    return "sm_$(target.cap.major)$(target.cap.minor)$suffix"
end

source_code(target::PTXCompilerTarget) = "ptx"

llvm_triple(target::PTXCompilerTarget) = Int===Int64 ? "nvptx64-nvidia-cuda" : "nvptx-nvidia-cuda"


function llvm_machine(target::PTXCompilerTarget)
    @static if :NVPTX ∉ LLVM.backends()
        return nothing
    end
    triple = llvm_triple(target)
    t = LLVM.Target(triple=triple)

    if !target.target_aware_tm
        return LLVM.TargetMachine(t, triple)
    end

    # this machine only drives the middle end; machine code is generated by an external,
    # up-to-date back-end that sees the true target. the cost model still needs to know
    # which operations the device supports, e.g., to vectorize `half` arithmetic into
    # `<2 x half>` (sm_53+), so use the newest CPU that both the in-process LLVM and the
    # device know (LLVM would degrade an unknown one to sm_20). this makes the optimized
    # IR depend on the device. without a suffix, the CPU leaves out the family and
    # architecture-specific features, which barely affect the cost model.
    known = LLVM.SubtargetInfo(LLVM.processor_features, t, triple)
    function newest(prefix, limit)
        limit = VersionNumber(limit.major, limit.minor)
        best, best_name = v"0", ""
        for name in known
            startswith(name, prefix) || continue
            # names like `sm_90a` select architecture-specific features
            n = tryparse(Int, chopprefix(name, prefix))
            n === nothing && continue
            v = VersionNumber(n ÷ 10, n % 10)
            if best < v <= limit
                best, best_name = v, name
            end
        end
        return best_name
    end
    cpu = newest("sm_", target.cap)

    # some operations also depend on the PTX ISA (e.g. `bf16` arithmetic on sm_90 needs
    # PTX 7.8). from LLVM 22 on, the subtarget defaults to the oldest ISA that supports
    # the CPU, and aborts on an older one, which `target.ptx` can be (libNVVM, for one,
    # picks its own ISA). before, it defaulted to PTX 6.0, and accepted any.
    features = ""
    if LLVM.version() < v"22"
        ptx = newest("ptx", target.ptx)
        isempty(ptx) || (features = "+$ptx")
    end

    return LLVM.TargetMachine(t, triple; cpu, features)
end

# match the layout computed by the NVPTX back-end (computeNVPTXDataLayout); components
# that match LLVM's defaults (small integers, floats, common vectors) are left implicit.
# note that the external back-end ignores the module datalayout and recomputes it from
# the target, so the middle end needs to match it exactly, or offsets folded early would
# disagree with the final layout. this notably affects i128, which Julia did not even
# align to 16 bytes before 1.12 (users may have to reject affected types, as kernel
# argument layouts will differ between such hosts and the device).
function llvm_datalayout(target::PTXCompilerTarget)
    if target.backend === :nvptx || target.backend === :llvmgpu
        nvptx_datalayout()
    elseif target.backend === :nvvm
        Int === Int64 || error("The NVVM back-end only supports 64-bit hosts")
        nvvm_datalayout()
    else
        error("PTXCompilerTarget.backend must be one of :nvptx, :nvvm, :llvmgpu; got $(repr(target.backend))")
    end
end

nvptx_datalayout() =
    # little endian
    "e-" *
    # on 32-bit systems, use 32-bit pointers, including for distributed shared
    # memory (addrspace 7). on 64-bit systems, use 64-bit pointers (the default).
    (Int === Int64 ? "" :  "p:32:32-p7:32:32-") *
    # tensor memory (addrspace 6) always uses 32-bit pointers
    "p6:32:32-" *
    # alignment of integer types
    "i64:64-i128:128-i256:256-" *
    # alignment of vector types
    "v16:16-v32:32-" *
    # native integer widths
    "n16:32:64"

# libNVVM rejects modules whose layout differs from its own in any way, including in
# spelling out the defaults. it differs from NVPTX's in not aligning i256 to 32 bytes.
nvvm_datalayout() =
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-" *
    "f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"

have_fma(@nospecialize(target::PTXCompilerTarget), T::Type) = true

dwarf_version(target::PTXCompilerTarget) = Int32(2) # Cuda only supports dwarfv2

can_vectorize(job::CompilerJob{PTXCompilerTarget}) = true

param_spill_address_space(@nospecialize(job::CompilerJob{PTXCompilerTarget})) = 1
param_spill_generic_casts(@nospecialize(job::CompilerJob{PTXCompilerTarget}), as::Int) = true

# NVPTX knows `block`, `cluster` and `device`. PTX has no scope for a warp, so use the block
# one for subgroups, like Clang does.
llvm_syncscope(::PTXCompilerTarget, name::String) =
    name in ("subgroup", "workgroup") ? "block" : name

## job

function Base.show(io::IO, @nospecialize(job::CompilerJob{PTXCompilerTarget}))
    print(io, "PTX CompilerJob of ", job.source)
    print(io, " for ", cpu_name(job.config.target))
    job.config.target.backend === :nvptx || print(io, " using ", job.config.target.backend)

    job.config.target.minthreads !== nothing && print(io, ", minthreads=$(job.config.target.minthreads)")
    job.config.target.maxthreads !== nothing && print(io, ", maxthreads=$(job.config.target.maxthreads)")
    job.config.target.blocks_per_sm !== nothing && print(io, ", blocks_per_sm=$(job.config.target.blocks_per_sm)")
    job.config.target.maxregs !== nothing && print(io, ", maxregs=$(job.config.target.maxregs)")
    job.config.target.clustersize !== nothing && print(io, ", clustersize=$(job.config.target.clustersize)")
    job.config.target.ftz && !job.config.target.fastmath && print(io, ", ftz")
    job.config.target.prec_div != (job.config.target.fastmath ? 0 : 2) && print(io, ", prec_div=$(job.config.target.prec_div)")
    !job.config.target.lsr && print(io, ", lsr=false")
    job.config.target.shared_recip !== :none && print(io, ", shared_recip=$(job.config.target.shared_recip)")
    job.config.target.math_diet !== :none && print(io, ", math_diet=$(job.config.target.math_diet)")
    job.config.target.cold_outline !== :none && print(io, ", cold_outline=$(job.config.target.cold_outline)")
    job.config.target.dual_scalar_slp && print(io, ", dual_scalar_slp")
    job.config.target.sparse_warp !== :none && print(io, ", sparse_warp=$(job.config.target.sparse_warp)")
    job.config.target.fastmath && print(io, ", fast math enabled")
    job.config.target.fuse_products || print(io, ", products fused by the back-end")
    job.config.target.fma_contraction || print(io, ", FMA contraction disabled")
    isempty(job.config.target.disable) || print(io, ", without ", job.config.target.disable)
end

# may the back-end and `ptxas` choose products to fuse?
contracts_products(target::PTXCompilerTarget) = target.fma_contraction && !target.fuse_products

# With fewer registers more threads run at the same time, and what doesn't fit goes to the stack. So many bytes of it for each
# thread do no harm that anybody has seen, which is what passes and back-ends go by that weigh the one against the other. (Of
# two forms of a kernel on an H100, the one with 8 bytes more and 8 % fewer instructions took 2 % less time.)
const FEW_BYTES_ON_THE_STACK = 16

const ptx_intrinsics = ("vprintf", "__assertfail", "malloc", "free")
isintrinsic(@nospecialize(job::CompilerJob{PTXCompilerTarget}), fn::String) =
    in(fn, ptx_intrinsics) ||
    # NVVM intrinsics that the in-process LLVM does not know about, e.g. selected by
    # libdevice's __CUDA_ARCH dispatch, are still supported by the external back-end.
    startswith(fn, "llvm.nvvm.")

function finish_module!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                        mod::LLVM.Module, entry::LLVM.Function)
    # before `optimize!` changes operands, and before libdevice is linked
    job.config.target.fuse_products && fuse_products!(mod)

    # tell NVVMReflect whether to flush denormals; this mirrors what Clang does
    # for `-fcuda-flush-denormals-to-zero` and is the only `__nvvm_reflect` key
    # LLVM's NVVMReflectPass honors besides `__CUDA_ARCH`. only emit it on the
    # toplevel module that runs through `optimize!`, as sub-modules (the cached
    # runtime, deferred jobs) don't need it and should not get module-level
    # flags that can collide when linked into the toplevel module.
    if job.config.toplevel
        mod.flags["nvvm-reflect-ftz", LLVM.ModuleFlagBehavior.Override] =
            Metadata(ConstantInt(Int32(job.config.target.ftz ? 1 : 0)))
    end

    # update calling convention
    for f in mod.functions
        # JuliaGPU/GPUCompiler.jl#97
        #f.callconv = LLVM.CallConv.PTXDevice
    end
    if job.config.kernel
        entry.callconv = LLVM.CallConv.PTXKernel
    end

    if job.config.kernel
        # mark `CGridConstant{T}` parameters as `byval align(64) readonly "nvvm.grid_constant"`
        # before `lower_byval` copies aggregates to stack. `grid_constant_pointer(x)` calls are
        # lowered later in `finish_ir!` after `RemoveJuliaAddrspacesPass` removes `addrspace(11)`.
        mark_grid_constants!(job, mod, entry)

        # work around bad byval codegen (JuliaGPU/GPUCompiler.jl#92)
        entry = lower_byval(job, mod, entry)

        # emit kernel property annotations into the module. these have to be in
        # place before optimization runs: LLVM's NVPTX target machine registers a
        # PipelineStart EP callback that schedules NVVMIntrRangePass, which calls
        # `getMaxNTID` on every function. That populates a module-keyed
        # `AnnotationCache` entry (empty, because `nvvm.annotations` isn't there
        # yet), and subsequent lookups by the asm printer hit the stale empty
        # entry instead of re-reading the metadata.
        annotations = Metadata[entry]

        # note that the entry is only marked as a kernel through its ptx_kernel calling
        # convention; the "kernel" nvvm.annotation is redundant (the back-end upgrades
        # it to the calling convention), and on LLVM >= 20 even causes miscompilations.

        # launch bounds are emitted in two forms: as nvvm.annotations metadata, consumed
        # by the in-process LLVM's passes (and auto-upgraded by the back-end), and as
        # function attributes, the form modern LLVM consumes directly.

        # expected CTA sizes
        if job.config.target.minthreads !== nothing
            bounds = ntuple(i -> i <= length(job.config.target.minthreads) ?
                                 job.config.target.minthreads[i] : 1, 3)
            for (bound, name) in zip(bounds, (:x, :y, :z))
                append!(annotations, [MDString("reqntid$name"),
                                      ConstantInt(Int32(bound))])
            end
            push!(entry.function_attributes,
                  StringAttribute("nvvm.reqntid", join(bounds, ",")))
        end
        if job.config.target.maxthreads !== nothing
            bounds = ntuple(i -> i <= length(job.config.target.maxthreads) ?
                                 job.config.target.maxthreads[i] : 1, 3)
            for (bound, name) in zip(bounds, (:x, :y, :z))
                append!(annotations, [MDString("maxntid$name"),
                                      ConstantInt(Int32(bound))])
            end
            push!(entry.function_attributes,
                  StringAttribute("nvvm.maxntid", join(bounds, ",")))
        end

        if job.config.target.blocks_per_sm !== nothing
            append!(annotations, [MDString("minctasm"),
                                  ConstantInt(Int32(job.config.target.blocks_per_sm))])
            push!(entry.function_attributes,
                  StringAttribute("nvvm.minctasm", string(job.config.target.blocks_per_sm)))
        end

        if job.config.target.maxregs !== nothing
            append!(annotations, [MDString("maxnreg"),
                                  ConstantInt(Int32(job.config.target.maxregs))])
            push!(entry.function_attributes,
                  StringAttribute("nvvm.maxnreg", string(job.config.target.maxregs)))
        end

        if job.config.target.clustersize !== nothing
            bounds = ntuple(i -> i <= length(job.config.target.clustersize) ?
                                 job.config.target.clustersize[i] : 1, 3)
            for (bound, name) in zip(bounds, (:x, :y, :z))
                append!(annotations, [MDString("cluster_dim_$name"),
                                      ConstantInt(Int32(bound))])
            end
            push!(entry.function_attributes,
                  StringAttribute("nvvm.cluster_dim", join(bounds, ",")))
        end

        if length(annotations) > 1
            push!(get!(mod.metadata, "nvvm.annotations").operands, MDNode(annotations))
        end
    end

    return entry
end

# Mark `CGridConstant{T}` kernel parameters with `align(64) readonly "nvvm.grid_constant"`
# so `lower_byval` leaves them in `.param` space, and keep `grid_constant_pointer` helpers
# externally visible through `optimize!` so DeadArgElim does not drop the parameter operand.
function mark_grid_constants!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                              mod::LLVM.Module, entry::LLVM.Function)
    args = classify_arguments(job, entry.function_type)
    has_gc = false
    for arg in args
        arg.typ <: CGridConstant || continue
        arg.cc == BITS_REF || error("CGridConstant argument of type $(arg.typ) must be passed by reference (byval)")
        attrs = entry.parameter_attributes[arg.idx]
        if !haskey(attrs, :byval)
            push!(attrs, TypeAttribute(:byval, convert(LLVMType, arg.typ)))
        end
        push!(attrs, EnumAttribute(:align, 64))
        push!(attrs, EnumAttribute(:readonly))
        push!(attrs, StringAttribute("nvvm.grid_constant"))
        has_gc = true
    end
    has_gc || return
    for fn in mod.functions
        occursin("grid_constant_pointer", fn.name) || continue
        fn.linkage = LLVM.Linkage.External
        push!(fn.function_attributes, EnumAttribute(:noinline))
    end
    return
end

# Lower `grid_constant_pointer(x)` calls after `RemoveJuliaAddrspacesPass` and
# `read_byval_in_place!` (in `finish_ir!`), when the `byval` parameter is in generic
# `addrspace(0)` and `ptrtoint` is legal.
function lower_grid_constant_pointers!(mod::LLVM.Module, entry::LLVM.Function)
    gc_params = Set{LLVM.Value}()
    for (i, param) in enumerate(entry.parameters)
        if haskey(entry.parameter_attributes[i], "nvvm.grid_constant")
            push!(gc_params, param)
        end
    end
    isempty(gc_params) && return

    function trace_grid_constant_param(val::LLVM.Value, seen=Set{LLVM.Value}())
        val in seen && return nothing
        push!(seen, val)
        val in gc_params && return val
        if val isa LLVM.BitCastInst || val isa LLVM.AddrSpaceCastInst ||
           val isa LLVM.GetElementPtrInst || val isa LLVM.FreezeInst
            return trace_grid_constant_param(val.operands[1], seen)
        elseif val isa LLVM.AllocaInst
            for use in val.uses
                user = use.user
                if user isa LLVM.CallInst
                    callee = user.called_operand
                    if callee isa LLVM.Function && startswith(callee.name, "llvm.memcpy.")
                        dst, src = user.operands[1], user.operands[2]
                        if dst == val || (dst isa LLVM.BitCastInst && dst.operands[1] == val)
                            r = trace_grid_constant_param(src, seen)
                            r !== nothing && return r
                        end
                    end
                elseif user isa LLVM.StoreInst && user.operands[2] == val
                    src = user.operands[1]
                    if src isa LLVM.LoadInst
                        r = trace_grid_constant_param(src.operands[1], seen)
                        r !== nothing && return r
                    end
                end
            end
        end
        return nothing
    end

    gc_helpers = Set{LLVM.Function}()
    calls_to_replace = Tuple{LLVM.CallInst, LLVM.Value}[]
    for bb in entry.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        callee = inst.called_operand
        callee isa LLVM.Function || continue
        occursin("grid_constant_pointer", callee.name) || continue
        length(inst.operands) >= 2 || continue
        root = trace_grid_constant_param(inst.operands[1])
        root === nothing && error("grid_constant_pointer argument does not trace to a CGridConstant kernel parameter: $(string(inst))")
        push!(calls_to_replace, (inst, root))
        push!(gc_helpers, callee)
    end

    @dispose builder=IRBuilder() begin
        for (call, root) in calls_to_replace
            position!(builder, LLVM.before(call))
            addr = ptrtoint!(builder, root, call.value_type)
            replace_uses!(call, addr)
            erase!(call)
        end
    end

    # Erase now-unused `grid_constant_pointer` helpers first, then placeholder declarations.
    for fn in gc_helpers
        isempty(fn.uses) && erase!(fn)
    end
    for fn in collect(mod.functions)
        if occursin("grid_constant_pointer", fn.name) && isempty(fn.uses)
            erase!(fn)
        end
    end
    for fn in collect(mod.functions)
        if fn.name in ("gpucompiler.grid_constant.placeholder", "jl_f_donotdelete") &&
           isempty(fn.uses)
            erase!(fn)
        end
    end
    return
end

function finish_linked_module!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                               mod::LLVM.Module)
    # fold `__nvvm_reflect` calls, now that libdevice has been linked. we do this
    # ourselves, and not from the in-process LLVM's NVVMReflectPass (scheduled by the
    # NVPTX TargetMachine's pipeline start callbacks since LLVM 17), because that pass
    # derives `__CUDA_ARCH` from the middle-end subtarget, which cannot represent
    # devices newer than the in-process LLVM. by folding before optimization, at the
    # true target, the built-in pass is left with nothing to do.
    nvvm_reflect!(job, mod)

    # propagate `target.fastmath` as `@fastmath`-everywhere semantics
    # (mirrors nvcc's `--use_fast_math`). post-link so that bodies pulled in
    # from libdevice and the runtime also get the flags.
    if job.config.target.fastmath
        apply_fastmath!(mod)
    end
    named = job.config.target.accuracies
    if named !== ()
        # (also if a method has changed since, and names another one)
        needed = accuracies_needed(mod)
        needed === nothing || named !== nothing && issubset(needed.names, map(first, named)) || throw(needed)
    end
    separate_parts!(mod, MathOptions(job.config.target); job.config.target.ftz, named=something(named, ()))
    # Pre-opt transcendental diet (before libdevice bodies are inlined by `optimize!`)
    if job.config.target.math_diet !== :none
        apply_transcendental_diet_pre_opt!(mod, job.config.target.math_diet;
                                           ftz=job.config.target.ftz)
    end
    # Decoupled FTZ: allow IEEE 0.5-ULP normal-float FTZ (`div.rn.ftz.f32`)
    # independently of monolithic `fastmath` algebraic reassociation.
    if job.config.target.ftz
        for f in mod.functions
            isdeclaration(f) && continue
            push!(f.function_attributes,
                  StringAttribute("denormal-fp-math-f32",
                                  "preserve-sign,preserve-sign"))
        end
    end
    return
end

function optimize_module!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                          mod::LLVM.Module)
    with_llvm_machine(job.config.target) do tm
        # TODO: Use the registered target passes (JuliaGPU/GPUCompiler.jl#450)
        @dispose pb=PassBuilder() begin
            register!(pb, PTXRSqrtFastPass())
            register!(pb, PTXFDivFastPass())
            register!(pb, PTXFSqrtFastPass())
            if optimization_option(job, :fastmath, true)
                add!(pb, PTXRSqrtFastPass())
                add!(pb, PTXFDivFastPass())
                add!(pb, PTXFSqrtFastPass())
            end

            add!(pb, FunctionPassManager()) do fpm
                # needed by GemmKernels.jl-like code
                add!(fpm, SpeculativeExecutionPass())

                # NVPTX's target machine info enables runtime unrolling,
                # but Julia's pass sequence only invokes the simple unroller.
                add!(fpm, LoopUnrollPass(; job.config.opt_level))
                add!(fpm, instcombine_pass(job))        # clean-up redundancy

                # Julia guards the load of a stack object that flows into a phi with a null
                # check, which keeps the object in memory. InstCombine only folds that check
                # once `RemoveJuliaAddrspacesPass` has run, after the last SROA of the main
                # pipeline, so promote the objects it frees here.
                add!(fpm, SROAPass())
                add!(fpm, LoopPassManager(; use_memory_ssa=true)) do lpm
                    add!(lpm, LICMPass())           # the inner runtime check might be
                                                    # outer loop invariant
                end

                # the above loop unroll pass might have unrolled regular, non-runtime nested loops.
                # that code still needs to be optimized (arguably, multiple unroll passes should be
                # scheduled by the Julia optimizer). do so here, instead of re-optimizing entirely.
                if job.config.opt_level == 2
                    add!(fpm, GVNPass())
                elseif job.config.opt_level == 1
                    add!(fpm, EarlyCSEPass())
                end
                add!(fpm, DSEPass())

                add!(fpm, SimplifyCFGPass())
                # Coalesce adjacent loads/stores exposed by `LoopUnrollPass` above before `finish_ir!`.
                if can_vectorize(job) && job.config.opt_level >= 2
                    add!(fpm, LoadStoreVectorizerPass())
                end
            end

            # get rid of the internalized functions; now possible unused
            add!(pb, GlobalDCEPass())

            run!(pb, mod, tm)
        end
    end
end

function finish_ir!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module,
                    entry::LLVM.Function)
    # Stage 1: PTX has no atomics on the stack, and NVPTX doesn't legalize them
    lower_local_atomics!(mod)

    target = job.config.target
    if job.config.kernel
        # Stage 2: read byval parameters in place (unwrapping FreezeInst & skipping nvvm.grid_constant)
        calls = target.backend === :nvvm || (target.cap >= v"7.0" && target.ptx >= v"7.7")
        entry = read_byval_in_place!(job, mod, entry; calls)

        # Stage 3: lower `grid_constant_pointer(x)` after `read_byval_in_place!` and
        # `RemoveJuliaAddrspacesPass` have remapped `byval` parameters out of `addrspace(11)`.
        lower_grid_constant_pointers!(mod, entry)
    end

    # Stage 4: transcendental diet + shared-divisor recip + approximate divisions + dual-scalar SLP
    lower_math!(mod, target)
    verify_behind("lower_math!", mod)
    if target.dual_scalar_slp
        DualScalarSLP.merge_twin_predicate_diamonds!(entry)
        verify_behind("merge_twin_predicate_diamonds!", mod)
        DualScalarSLP.dual_scalar_pack!(mod; pack_selects=true, pack_phis=true)
        verify_behind("dual_scalar_pack!", mod)
    end

    # Stage 5: skip the warps without work
    if target.sparse_warp !== :none && job.config.kernel
        info = SparseWarpDispatch.inject_sparse_warp_prologue!(mod; mode=target.sparse_warp)
        entry = mod.functions[info.fn_name]
    end

    return entry
end

function finish_kernel!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module,
                        entry::LLVM.Function)
    # move what few threads reach to functions of its own
    if !job.config.only_entry
        apply_cold_region_outliner!(mod, entry; mode=job.config.target.cold_outline)
    end

    # store without filling the cache what the kernel only writes, and load 256 bytes at once from
    # what it only reads
    lower_ptx_streaming_mem!(job, mod, entry)
    return
end

function _declare_pure_intrinsic!(mod::LLVM.Module, name::String, ft::LLVM.FunctionType)
    get!(mod.functions, name) do
        fn = LLVM.Function(mod, name, ft)
        push!(fn.function_attributes, EnumAttribute("nounwind"))
        if LLVM.version() >= v"16"
            push!(fn.function_attributes, EnumAttribute("memory", LLVM.MemoryEffects(:none).data))
        else
            push!(fn.function_attributes, EnumAttribute("readnone"))
        end
        return fn
    end
end

## SharedDivisorRecipPass (`0-ULP*` / `<=1-ULP` Branchless Reciprocal of a Repeated Divisor)
#
# Detects same-BB (and SSA-dominated cross-BB) multiple `fdiv float` instructions sharing
# the exact same divisor `d`.
#
# Supported modes:
#   - `:div_rn`                : 1x IEEE `div.rn.f32(1.0, d)` + Kx fmul (count >= 2)
#   - `:rcp_2nr`               : 1x `rcp.approx.f32(d)` (NO `.ftz`) + 2x NR FMA + Kx fmul
#   - `:rcp_2nr_markstein`     : `:rcp_2nr` + 1 Markstein residual FMA per RHS
#   - `:rcp_2nr_all`           : `:rcp_2nr` across shared + single-use f32 fdivs
#   - `:rcp_2nr_markstein_all` : `:rcp_2nr_markstein` across shared + single-use f32 fdivs
function shared_divisor_recip!(mod::LLVM.Module, mode::Symbol)
    mode === :none && return (n_groups=0, n_fdivs_rewritten=0)
    mode in (:div_rn, :rcp_2nr, :rcp_2nr_markstein, :rcp_2nr_all, :rcp_2nr_markstein_all) ||
        error("Unknown shared_recip mode: $(repr(mode))")

    f32 = LLVM.FloatType()
    one_f32 = ConstantFP(f32, 1.0f0)
    use_rcp = mode !== :div_rn
    use_markstein = mode === :rcp_2nr_markstein || mode === :rcp_2nr_markstein_all
    include_single = mode === :rcp_2nr_all || mode === :rcp_2nr_markstein_all
    min_uses = include_single ? 1 : 2

    fma_ft = LLVM.FunctionType(f32, [f32, f32, f32])
    rcp_ft = LLVM.FunctionType(f32, [f32])
    fma_fn = use_rcp ? _declare_pure_intrinsic!(mod, "llvm.fma.f32", fma_ft) : nothing
    # Use InlineAsm `rcp.approx.f32` (NO `.ftz`!) marked `nounwind memory(none)` so it lowers
    # identically on ALL backends (`:nvvm`, `:llvmgpu`, `:nvptx`).
    rcp_asm = use_rcp ? LLVM.InlineAsm(rcp_ft, "rcp.approx.f32 \$0, \$1;", "=f,f", false) : nothing

    function emit_recip!(builder::IRBuilder, d::LLVM.Value, anchor::LLVM.Instruction)
        position!(builder, LLVM.before(anchor))
        if !use_rcp
            r = fdiv!(builder, one_f32, d)
            return r, nothing
        else
            r0 = call!(builder, rcp_ft, rcp_asm, [d])
            _mark_call_readnone!(r0)
            nd = fneg!(builder, d)
            e1 = call!(builder, fma_ft, fma_fn, [nd, r0, one_f32])
            r1 = call!(builder, fma_ft, fma_fn, [e1, r0, r0])
            e2 = call!(builder, fma_ft, fma_fn, [nd, r1, one_f32])
            r2 = call!(builder, fma_ft, fma_fn, [e2, r1, r1])
            return r2, nd
        end
    end

    function emit_quotient!(builder::IRBuilder, a::LLVM.Value, r::LLVM.Value,
                            nd::Union{Nothing,LLVM.Value}, inst::LLVM.Instruction)
        position!(builder, LLVM.before(inst))
        if a isa LLVM.ConstantFP && convert(Float32, a) == 1.0f0
            return r
        end
        q0 = fmul!(builder, a, r)
        if use_markstein && nd !== nothing
            rem = call!(builder, fma_ft, fma_fn, [nd, q0, a])
            return call!(builder, fma_ft, fma_fn, [r, rem, q0])
        end
        return q0
    end

    n_groups = 0
    n_rewritten = 0

    @dispose builder=IRBuilder() begin
        for f in mod.functions
            isdeclaration(f) && continue
            # erased at the end, as divisors that are quotients are looked up by their old value
            replaced = LLVM.FDivInst[]
            dom_recips = Dict{LLVM.Value, Tuple{LLVM.Value, Union{Nothing,LLVM.Value}}}()
            def_bb_of(v) = v isa LLVM.Instruction ? LLVM.parent(v) : nothing

            fn_denom_uses = Dict{LLVM.Value, Int}()
            for bb in f.blocks, inst in bb.instructions
                (inst isa LLVM.FDivInst && inst.value_type == f32 && !inst.fast_math.afn) || continue
                d = inst.operands[2]
                fn_denom_uses[d] = get(fn_denom_uses, d, 0) + 1
            end

            for bb in f.blocks
                order = LLVM.Value[]
                groups = Dict{LLVM.Value, Vector{LLVM.FDivInst}}()
                for inst in bb.instructions
                    (inst isa LLVM.FDivInst && inst.value_type == f32 && !inst.fast_math.afn) || continue
                    d = inst.operands[2]
                    if !haskey(groups, d)
                        push!(order, d)
                        groups[d] = LLVM.FDivInst[]
                    end
                    push!(groups[d], inst)
                end

                for d in order
                    divs = groups[d]
                    is_def_bb = (def_bb_of(d) == bb)
                    total_uses = get(fn_denom_uses, d, length(divs))

                    if haskey(dom_recips, d)
                        r, nd = dom_recips[d]
                        for inst in divs
                            a = inst.operands[1]
                            q = emit_quotient!(builder, a, r, nd, inst)
                            replace_uses!(inst, q)
                            push!(replaced, inst)
                            n_rewritten += 1
                        end
                        continue
                    end

                    eligible = (length(divs) >= min_uses) || (is_def_bb && total_uses >= min_uses)
                    eligible || continue

                    if !use_rcp && length(divs) == 1 && !is_def_bb
                        continue
                    end
                    if !use_rcp && length(divs) == 1 && total_uses < 2
                        continue
                    end

                    first_div = divs[1]
                    if !use_rcp && first_div.operands[1] isa LLVM.ConstantFP &&
                       convert(Float32, first_div.operands[1]) == 1.0f0
                        r, nd = first_div, nothing
                        start_idx = 2
                    else
                        # `d` itself may have been replaced, if it is a quotient
                        r, nd = emit_recip!(builder, first_div.operands[2], first_div)
                        start_idx = 1
                    end
                    n_groups += 1
                    if is_def_bb && total_uses > length(divs)
                        dom_recips[d] = (r, nd)
                    end
                    for k in start_idx:length(divs)
                        inst = divs[k]
                        a = inst.operands[1]
                        q = emit_quotient!(builder, a, r, nd, inst)
                        replace_uses!(inst, q)
                        push!(replaced, inst)
                        n_rewritten += 1
                    end
                end
            end
            foreach(erase!, replaced)
        end
    end
    return (n_groups=n_groups, n_fdivs_rewritten=n_rewritten)
end

# Have the back-end select `div.approx` for the f32 divisions, also where an earlier pass has
# chosen `div.full`. They stay instructions with a flag: with calls of the intrinsic instead,
# libNVVM has kept three branches on the same condition that it writes as one otherwise.
#
# Of a divisor above 2^126, whose reciprocal is subnormal, `div.approx` makes 0, and `div.full`
# scales that, too. For all others, they give the same bits. So does `rcp.approx`, which back-ends
# select for `1 / x` with the flag, and which scales all divisors.
function approximate_fdiv!(mod::LLVM.Module)
    f32 = LLVM.FloatType()
    changed = false
    if haskey(mod.functions, "llvm.nvvm.div.full")
        @dispose builder=IRBuilder() begin
            for use in collect(mod.functions["llvm.nvvm.div.full"].uses)
                call = use.user::LLVM.CallInst
                position!(builder, LLVM.before(call))
                replace_uses!(call, fdiv!(builder, call.arguments...))
                erase!(call)
                changed = true
            end
        end
    end
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FDivInst || continue
        T = inst.value_type
        T == f32 || (T isa LLVM.VectorType && T.element_type == f32) || continue
        inst.fast_math.afn = true
        changed = true
    end
    return changed
end

# Lower the f32 divisions that are left to an approximate instruction, also where an earlier pass
# has chosen `div.full`. Always one without `.ftz`: it scales subnormal divisors by 2^24, while
# `0 / x` with a flushed `x` is NaN behind a check of `x == 0` that doesn't flush.
function lower_fdiv!(mod::LLVM.Module, intrinsic::String)
    f32 = LLVM.FloatType()
    is_f32(T) = T == f32 || (T isa LLVM.VectorType && T.element_type == f32)
    binary = LLVM.FunctionType(f32, [f32, f32])
    intr = _declare_pure_intrinsic!(mod, intrinsic, binary)
    if intrinsic != "llvm.nvvm.div.full" && haskey(mod.functions, "llvm.nvvm.div.full")
        replace_uses!(mod.functions["llvm.nvvm.div.full"], intr)
    end

    divisions = LLVM.FDivInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FDivInst || continue
        is_f32(inst.value_type) || continue
        inst.fast_math.afn && continue
        push!(divisions, inst)
    end
    isempty(divisions) && return false

    @dispose builder=IRBuilder() begin
        for inst in divisions
            lhs, rhs = inst.operands
            position!(builder, LLVM.before(inst))
            T = inst.value_type
            replacement = if T isa LLVM.VectorType
                vec = LLVM.UndefValue(T)
                for i in 0:T.length-1
                    idx = ConstantInt(Int32(i))
                    a = extract_element!(builder, lhs, idx)
                    b = extract_element!(builder, rhs, idx)
                    q = call!(builder, binary, intr, [a, b])
                    vec = insert_element!(builder, vec, q, idx)
                end
                vec
            else
                call!(builder, binary, intr, [lhs, rhs])
            end
            replace_uses!(inst, replacement)
            erase!(inst)
        end
    end
    return true
end

## Automated Write-Only Streaming Stores (`STG.E.NA desc[UR4]`) & `L2::256B` Read-Only Loads
## (sm_100 `v4+v4 -> v8` 256-bit coalescer + optional f32x2 `b64` SLP pack)

const STREAMING_PACK_F32X2 = Ref{Bool}(false)

function _take_exported_scopes!(mod::LLVM.Module, md_name::String, entry_name::String)
    scope_names = Set{String}()
    caller_certified = false
    if haskey(mod.metadata, md_name)
        md = mod.metadata[md_name]
        for node in md.operands
            node isa LLVM.MDNode || continue
            ops = collect(node.operands)
            length(ops) >= 2 || continue
            ops[1] isa LLVM.MDString && String(ops[1]) == entry_name || continue
            start_idx = 2
            if md_name == "gpu.writeonly_streaming_scopes" && length(ops) >= 3 &&
               ops[2] isa LLVM.ConstantAsMetadata
                cval = LLVM.Value(ops[2])
                if cval isa ConstantInt
                    caller_certified = convert(Int, cval) != 0
                    start_idx = 3
                end
            end
            for i in start_idx:length(ops)
                ops[i] isa LLVM.MDString && push!(scope_names, String(ops[i]))
            end
        end
        empty!(md.operands)
    end
    return scope_names, caller_certified
end

function _alias_scope_name(sc::LLVM.Metadata)
    sc isa LLVM.MDNode || return nothing
    for op in sc.operands
        op isa LLVM.MDString && return String(op)
    end
    return nothing
end

function _inst_scope_names(inst::LLVM.Instruction)
    md = LLVM.metadata(inst)
    haskey(md, LLVM.MD_alias_scope) || return nothing
    ops = collect(md[LLVM.MD_alias_scope].operands)
    isempty(ops) && return nothing
    names = String[]
    for sc in ops
        nm = _alias_scope_name(sc)
        nm === nothing && return nothing
        push!(names, nm)
    end
    return sort!(unique!(names))
end

function _inst_in_scopes(inst::LLVM.Instruction, allowed_scope_names::Set{String})
    isempty(allowed_scope_names) && return false
    names = _inst_scope_names(inst)
    names === nothing && return false
    return all(in(allowed_scope_names), names)
end

function _peel_index_const(val::LLVM.Value, scale::Int64=Int64(1), depth::Int=0)
    depth > 10 && return val, Int64(0)
    if val isa LLVM.ConstantInt
        return nothing, convert(Int64, val) * scale
    elseif val isa LLVM.ZExtInst || val isa LLVM.SExtInst || val isa LLVM.FreezeInst
        b, c = _peel_index_const(val.operands[1], scale, depth + 1)
        return b === nothing ? nothing : (b, LLVM.value_type(val)), c
    elseif val isa LLVM.ShlInst && val.operands[2] isa LLVM.ConstantInt
        sh = Int(convert(Int64, val.operands[2]))
        if 0 <= sh <= 12
            b, c = _peel_index_const(val.operands[1], scale << sh, depth + 1)
            return b === nothing ? nothing : (:shl, b, sh), c
        end
    elseif val isa LLVM.MulInst && val.operands[2] isa LLVM.ConstantInt
        m = convert(Int64, val.operands[2])
        b, c = _peel_index_const(val.operands[1], scale * m, depth + 1)
        return b === nothing ? nothing : (:mul, b, m), c
    elseif val isa LLVM.AddInst
        lhs, rhs = val.operands[1], val.operands[2]
        if rhs isa LLVM.ConstantInt
            b, c = _peel_index_const(lhs, scale, depth + 1)
            return b, c + convert(Int64, rhs) * scale
        elseif lhs isa LLVM.ConstantInt
            b, c = _peel_index_const(rhs, scale, depth + 1)
            return b, c + convert(Int64, lhs) * scale
        end
    elseif val isa LLVM.OrInst
        lhs, rhs = val.operands[1], val.operands[2]
        if rhs isa LLVM.ConstantInt
            k = convert(Int64, rhs)
            if k >= 0 && k < (Int64(1) << min(60, _known_trailing_zeros(lhs)))
                b, c = _peel_index_const(lhs, scale, depth + 1)
                return b, c + k * scale
            end
        elseif lhs isa LLVM.ConstantInt
            k = convert(Int64, lhs)
            if k >= 0 && k < (Int64(1) << min(60, _known_trailing_zeros(rhs)))
                b, c = _peel_index_const(rhs, scale, depth + 1)
                return b, c + k * scale
            end
        end
    end
    return val, Int64(0)
end

function _ptr_base_and_offset(ptr::LLVM.Value, dl::LLVM.DataLayout)
    off = Int64(0)
    cur = ptr
    var_terms = Any[]
    for _ in 1:16
        if cur isa LLVM.BitCastInst || cur isa LLVM.AddrSpaceCastInst || cur isa LLVM.FreezeInst
            cur = cur.operands[1]
        elseif cur isa LLVM.GetElementPtrInst
            co = LLVM.constant_offset(cur, dl)
            if co !== nothing
                off += Int64(co)
                cur = cur.operands[1]
            elseif length(cur.operands) == 2
                elem_bytes = Int64(LLVM.abi_size(dl, LLVM.source_element_type(cur)))
                idx_base, idx_c = _peel_index_const(cur.operands[2], elem_bytes)
                off += idx_c
                idx_base === nothing || push!(var_terms, (elem_bytes, idx_base))
                cur = cur.operands[1]
            else
                break
            end
        else
            break
        end
    end
    key = isempty(var_terms) ? cur : (cur, Tuple(var_terms))
    return key, off
end

function _known_trailing_zeros(val::LLVM.Value, depth::Int=0)::Int
    depth > 12 && return 0
    if val isa LLVM.ConstantInt
        u = reinterpret(UInt64, convert(Int64, val))
        return u == 0 ? 64 : trailing_zeros(u)
    elseif val isa LLVM.ShlInst
        rhs = val.operands[2]
        rhs isa LLVM.ConstantInt || return 0
        sh = Int(convert(Int64, rhs))
        return 0 <= sh <= 60 ? min(64, _known_trailing_zeros(val.operands[1], depth + 1) + sh) : 0
    elseif val isa LLVM.MulInst
        lhs, rhs = val.operands[1], val.operands[2]
        if rhs isa LLVM.ConstantInt
            u = reinterpret(UInt64, convert(Int64, rhs))
            return u == 0 ? 64 : min(64, _known_trailing_zeros(lhs, depth + 1) + trailing_zeros(u))
        elseif lhs isa LLVM.ConstantInt
            u = reinterpret(UInt64, convert(Int64, lhs))
            return u == 0 ? 64 : min(64, _known_trailing_zeros(rhs, depth + 1) + trailing_zeros(u))
        end
    elseif val isa LLVM.AddInst || val isa LLVM.SubInst || val isa LLVM.OrInst
        return min(_known_trailing_zeros(val.operands[1], depth + 1),
                   _known_trailing_zeros(val.operands[2], depth + 1))
    elseif val isa LLVM.ZExtInst || val isa LLVM.SExtInst || val isa LLVM.FreezeInst
        return _known_trailing_zeros(val.operands[1], depth + 1)
    end
    return 0
end

function _known_upper_bound(val::LLVM.Value, depth::Int=0)::Union{Nothing,Int64}
    depth > 12 && return nothing
    if val isa LLVM.ConstantInt
        c = convert(Int64, val)
        return c >= 0 ? c + 1 : nothing
    elseif val isa LLVM.CallInst
        best = nothing
        for u in LLVM.uses(val)
            cmp = u.user
            cmp isa LLVM.ICmpInst || continue
            LLVM.predicate(cmp) == LLVM.API.LLVMIntULT || continue
            cmp.operands[1] == val && cmp.operands[2] isa LLVM.ConstantInt || continue
            is_assumed = false
            for cu in LLVM.uses(cmp)
                ass = cu.user
                if ass isa LLVM.CallInst && ass.called_operand isa LLVM.Function &&
                   ass.called_operand.name == "llvm.assume"
                    is_assumed = true
                    break
                end
            end
            if is_assumed
                c = convert(Int64, cmp.operands[2])
                if c > 0
                    best = best === nothing ? c : min(best, c)
                end
            end
        end
        best !== nothing && return best
        md = LLVM.metadata(val)
        if haskey(md, LLVM.MD_range)
            ops = collect(md[LLVM.MD_range].operands)
            if length(ops) == 2 && ops[1] isa LLVM.ConstantAsMetadata && ops[2] isa LLVM.ConstantAsMetadata
                lo_v = LLVM.Value(ops[1])
                hi_v = LLVM.Value(ops[2])
                if lo_v isa LLVM.ConstantInt && hi_v isa LLVM.ConstantInt
                    lo = convert(Int64, lo_v); hi = convert(Int64, hi_v)
                    (lo >= 0 && hi > lo) && return hi
                end
            end
        end
        return nothing
    elseif val isa LLVM.ShlInst
        rhs = val.operands[2]
        rhs isa LLVM.ConstantInt || return nothing
        sh = Int(convert(Int64, rhs))
        (0 <= sh <= 20) || return nothing
        ub = _known_upper_bound(val.operands[1], depth + 1)
        return ub === nothing ? nothing : (ub << sh)
    elseif val isa LLVM.MulInst
        lhs, rhs = val.operands[1], val.operands[2]
        if rhs isa LLVM.ConstantInt
            c = convert(Int64, rhs)
            c > 0 || return nothing
            ub = _known_upper_bound(lhs, depth + 1)
            return ub === nothing ? nothing : ub * c
        elseif lhs isa LLVM.ConstantInt
            c = convert(Int64, lhs)
            c > 0 || return nothing
            ub = _known_upper_bound(rhs, depth + 1)
            return ub === nothing ? nothing : ub * c
        end
    elseif val isa LLVM.AndInst
        lhs, rhs = val.operands[1], val.operands[2]
        if rhs isa LLVM.ConstantInt
            m = convert(Int64, rhs)
            return m >= 0 ? m + 1 : nothing
        elseif lhs isa LLVM.ConstantInt
            m = convert(Int64, lhs)
            return m >= 0 ? m + 1 : nothing
        end
    elseif val isa LLVM.ZExtInst || val isa LLVM.FreezeInst
        return _known_upper_bound(val.operands[1], depth + 1)
    end
    return nothing
end

function _tidx_byte_stride(val::LLVM.Value, dl::LLVM.DataLayout,
                           cache::Dict{LLVM.Value,Any}=Dict{LLVM.Value,Any}())
    cached = get(cache, val, :miss)
    cached === :pending && return :pending
    cached !== :miss && return cached
    cache[val] = :pending
    res = _tidx_byte_stride_impl(val, dl, cache)
    if res === :pending
        delete!(cache, val)
    else
        cache[val] = res
    end
    return res
end

function _tidx_byte_stride_impl(val::LLVM.Value, dl::LLVM.DataLayout, cache::Dict{LLVM.Value,Any})
    if val isa LLVM.Constant || val isa LLVM.Argument
        return 0
    elseif val isa LLVM.CallInst
        callee = val.called_operand
        callee isa LLVM.Function || return nothing
        name = callee.name
        if name == "llvm.nvvm.read.ptx.sreg.tid.x"
            return 1
        elseif startswith(name, "llvm.nvvm.read.ptx.sreg.tid.") ||
               startswith(name, "llvm.nvvm.read.ptx.sreg.ctaid.") ||
               startswith(name, "llvm.nvvm.read.ptx.sreg.ntid.") ||
               startswith(name, "llvm.nvvm.read.ptx.sreg.nctaid.") ||
               startswith(name, "llvm.nvvm.read.ptx.sreg.laneid")
            return 0
        end
        return nothing
    elseif val isa LLVM.ZExtInst || val isa LLVM.SExtInst || val isa LLVM.TruncInst ||
           val isa LLVM.BitCastInst || val isa LLVM.AddrSpaceCastInst ||
           val isa LLVM.PtrToIntInst || val isa LLVM.IntToPtrInst ||
           val isa LLVM.FreezeInst || val isa LLVM.ExtractValueInst
        return _tidx_byte_stride(val.operands[1], dl, cache)
    elseif val isa LLVM.AddInst || val isa LLVM.SubInst
        a = _tidx_byte_stride(val.operands[1], dl, cache)
        b = _tidx_byte_stride(val.operands[2], dl, cache)
        if a === :pending && b == 0
            return :pending
        elseif b === :pending && a == 0 && val isa LLVM.AddInst
            return :pending
        end
        (a isa Int && b isa Int) || return nothing
        return val isa LLVM.AddInst ? a + b : a - b
    elseif val isa LLVM.OrInst
        lhs, rhs = val.operands[1], val.operands[2]
        a = _tidx_byte_stride(lhs, dl, cache)
        b = _tidx_byte_stride(rhs, dl, cache)
        (a == 0 && b == 0) && return 0
        if a isa Int && a != 0 && rhs isa LLVM.ConstantInt
            c = Int(convert(Int64, rhs))
            low = abs(a) & -abs(a)
            return (0 <= c < low) ? a : nothing
        elseif b isa Int && b != 0 && lhs isa LLVM.ConstantInt
            c = Int(convert(Int64, lhs))
            low = abs(b) & -abs(b)
            return (0 <= c < low) ? b : nothing
        elseif a == 0 && b isa Int && b != 0
            tz = _known_trailing_zeros(lhs)
            ub = _known_upper_bound(rhs)
            if tz > 0 && ub !== nothing && ub <= (Int64(1) << min(60, tz))
                return b
            end
        elseif b == 0 && a isa Int && a != 0
            tz = _known_trailing_zeros(rhs)
            ub = _known_upper_bound(lhs)
            if tz > 0 && ub !== nothing && ub <= (Int64(1) << min(60, tz))
                return a
            end
        end
        return nothing
    elseif val isa LLVM.MulInst
        lhs, rhs = val.operands[1], val.operands[2]
        a = _tidx_byte_stride(lhs, dl, cache)
        b = _tidx_byte_stride(rhs, dl, cache)
        (a == 0 && b == 0) && return 0
        if a isa Int && a != 0 && rhs isa LLVM.ConstantInt
            return a * Int(convert(Int64, rhs))
        elseif b isa Int && b != 0 && lhs isa LLVM.ConstantInt
            return b * Int(convert(Int64, lhs))
        end
        return nothing
    elseif val isa LLVM.ShlInst
        lhs, rhs = val.operands[1], val.operands[2]
        a = _tidx_byte_stride(lhs, dl, cache)
        a == 0 && return 0
        if a isa Int && rhs isa LLVM.ConstantInt
            sh = Int(convert(Int64, rhs))
            return 0 <= sh <= 20 ? (a << sh) : nothing
        end
        return nothing
    elseif val isa LLVM.GetElementPtrInst
        base = _tidx_byte_stride(val.operands[1], dl, cache)
        nops = length(val.operands)
        if base === :pending
            for op_i in 2:nops
                _tidx_byte_stride(val.operands[op_i], dl, cache) == 0 || return nothing
            end
            return :pending
        end
        base isa Int || return nothing
        if nops == 2
            idx_s = _tidx_byte_stride(val.operands[2], dl, cache)
            idx_s isa Int || return nothing
            elem_ty = LLVM.source_element_type(val)
            elem_bytes = Int(LLVM.abi_size(dl, elem_ty))
            return base + idx_s * elem_bytes
        else
            ty = LLVM.source_element_type(val)
            stride = base
            for op_i in 2:nops
                idx_val = val.operands[op_i]
                idx_s = _tidx_byte_stride(idx_val, dl, cache)
                idx_s isa Int || return nothing
                if op_i == 2
                    stride += idx_s * Int(LLVM.abi_size(dl, ty))
                elseif ty isa LLVM.ArrayType
                    ty = ty.element_type
                    stride += idx_s * Int(LLVM.abi_size(dl, ty))
                elseif ty isa LLVM.VectorType
                    ty = ty.element_type
                    stride += idx_s * Int(LLVM.abi_size(dl, ty))
                elseif ty isa LLVM.StructType
                    idx_s == 0 || return nothing
                    idx_val isa LLVM.ConstantInt || return nothing
                    ty = ty.elements[Int(convert(Int64, idx_val)) + 1]
                else
                    return nothing
                end
            end
            return stride
        end
    elseif val isa LLVM.PHIInst
        agreed = :pending
        for (inc_val, _) in val.incoming
            s = _tidx_byte_stride(inc_val, dl, cache)
            s === :pending && continue
            s isa Int || return nothing
            if agreed === :pending
                agreed = s
            elseif agreed != s
                return nothing
            end
        end
        return agreed
    elseif val isa LLVM.SelectInst
        a = _tidx_byte_stride(val.operands[2], dl, cache)
        b = _tidx_byte_stride(val.operands[3], dl, cache)
        (a isa Int && b isa Int && a == b) ? a : nothing
    elseif val isa LLVM.LoadInst
        ptr = val.operands[1]
        as = LLVM.addrspace(ptr.value_type)
        if as == 101 || ptr isa LLVM.Argument
            return 0
        end
        cur = ptr
        for _ in 1:16
            if cur isa LLVM.Argument
                return 0
            elseif cur isa LLVM.GetElementPtrInst || cur isa LLVM.BitCastInst ||
                   cur isa LLVM.AddrSpaceCastInst
                cur = cur.operands[1]
            else
                break
            end
        end
        return nothing
    end
    return nothing
end

function _ptx_mem_type_info(T::LLVMType, cap::VersionNumber, ptx::VersionNumber)
    f32 = LLVM.FloatType()
    f64 = LLVM.DoubleType()
    i32 = LLVM.Int32Type()
    i64 = LLVM.Int64Type()
    if T == f32
        return (".f32", "f", 1, f32, false)
    elseif T == i32
        return (".b32", "r", 1, i32, false)
    elseif T == f64
        return (".f64", "d", 1, f64, false)
    elseif T == i64
        return (".b64", "l", 1, i64, false)
    elseif T isa LLVM.VectorType
        el = T.element_type
        len = Int(T.length)
        if len == 2 && el == f32
            return (".v2.f32", "f", 2, f32, false)
        elseif len == 2 && el == i32
            return (".v2.b32", "r", 2, i32, false)
        elseif len == 4 && el == f32
            return (".v4.f32", "f", 4, f32, false)
        elseif len == 4 && el == i32
            return (".v4.b32", "r", 4, i32, false)
        elseif len == 2 && el == f64
            return (".v2.f64", "d", 2, f64, false)
        elseif len == 2 && el == i64
            return (".v2.b64", "l", 2, i64, false)
        elseif len == 8 && (el == f32 || el == i32)
            suf = el == f32 ? ".v8.f32" : ".v8.b32"
            con = el == f32 ? "f" : "r"
            native_v8 = (cap >= v"10.0" && ptx >= v"8.8")
            return (suf, con, 8, el, !native_v8)
        elseif len == 4 && (el == f64 || el == i64)
            suf = el == f64 ? ".v4.f64" : ".v4.b64"
            con = el == f64 ? "d" : "l"
            native_v8 = (cap >= v"10.0" && ptx >= v"8.8")
            return (suf, con, 4, el, !native_v8)
        end
    end
    return nothing
end

function _copy_alias_md!(dst::LLVM.Instruction, src::LLVM.Instruction)
    src_md = LLVM.metadata(src)
    dst_md = LLVM.metadata(dst)
    for kind in (LLVM.MD_alias_scope, LLVM.MD_noalias)
        if haskey(src_md, kind)
            dst_md[kind] = src_md[kind]
        end
    end
    dst.debug_location = src.debug_location
    return dst
end

function _mark_call_readonly!(c::LLVM.CallInst)
    push!(c.function_attributes, EnumAttribute("nounwind"))
    if LLVM.version() >= v"16"
        push!(c.function_attributes, EnumAttribute("memory", LLVM.MemoryEffects(:read).data))
    else
        push!(c.function_attributes, EnumAttribute("readonly"))
    end
    return c
end

function _mark_call_readnone!(c::LLVM.CallInst)
    push!(c.function_attributes, EnumAttribute("nounwind"))
    if LLVM.version() >= v"16"
        push!(c.function_attributes, EnumAttribute("memory", LLVM.MemoryEffects(:none).data))
    else
        push!(c.function_attributes, EnumAttribute("readnone"))
    end
    return c
end

function _emit_f32x2_packed_store!(builder::IRBuilder, addr_i64::LLVM.Value,
                                   lanes::Vector{LLVM.Value}, pol_ef::LLVM.Value,
                                   src_inst::LLVM.Instruction)
    i64 = LLVM.Int64Type()
    void_ty = LLVM.VoidType()
    v2f32 = LLVM.VectorType(LLVM.FloatType(), 2)
    npairs = length(lanes) ÷ 2
    pairs = LLVM.Value[]
    for p in 1:npairs
        v = LLVM.UndefValue(v2f32)
        v = insert_element!(builder, v, lanes[2p - 1], ConstantInt(Int32(0)))
        v = insert_element!(builder, v, lanes[2p],     ConstantInt(Int32(1)))
        push!(pairs, bitcast!(builder, v, i64))
    end
    suf = npairs == 4 ? ".v4.b64" : (npairs == 2 ? ".v2.b64" : ".b64")
    if npairs == 1
        asm_str = "st.global.L1::no_allocate.L2::cache_hint.b64 [\$0], \$1, \$2;"
        ft = LLVM.FunctionType(void_ty, [i64, i64, i64])
        ia = LLVM.InlineAsm(ft, asm_str, "l,l,l", true)
        c = call!(builder, ft, ia, [addr_i64, pairs[1], pol_ef])
    else
        reg_list = join(["\$$k" for k in 1:npairs], ", ")
        pol_idx = npairs + 1
        asm_str = "st.global.L1::no_allocate.L2::cache_hint$(suf) [\$0], {$(reg_list)}, \$$(pol_idx);"
        cons = "l," * join(fill("l", npairs), ",") * ",l"
        ft = LLVM.FunctionType(void_ty, LLVMType[i64, fill(i64, npairs)..., i64])
        ia = LLVM.InlineAsm(ft, asm_str, cons, true)
        c = call!(builder, ft, ia, LLVM.Value[addr_i64, pairs..., pol_ef])
    end
    _copy_alias_md!(c, src_inst)
    return c
end

function _emit_f32x2_packed_load!(builder::IRBuilder, addr_i64::LLVM.Value,
                                  nlanes::Int, nc::String, src_inst::LLVM.Instruction)
    i64 = LLVM.Int64Type()
    v2f32 = LLVM.VectorType(LLVM.FloatType(), 2)
    npairs = nlanes ÷ 2
    suf = npairs == 4 ? ".v4.b64" : (npairs == 2 ? ".v2.b64" : ".b64")
    lanes = LLVM.Value[]
    if npairs == 1
        asm_str = "ld.global$(nc).L2::256B.b64 \$0, [\$1];"
        ft = LLVM.FunctionType(i64, [i64])
        ia = LLVM.InlineAsm(ft, asm_str, "=l,l", false)
        c = call!(builder, ft, ia, [addr_i64])
        _mark_call_readonly!(c)
        _copy_alias_md!(c, src_inst)
        v2 = bitcast!(builder, c, v2f32)
        push!(lanes, extract_element!(builder, v2, ConstantInt(Int32(0))))
        push!(lanes, extract_element!(builder, v2, ConstantInt(Int32(1))))
    else
        ret_struct = LLVM.StructType(fill(i64, npairs))
        reg_list = join(["\$$(k - 1)" for k in 1:npairs], ", ")
        asm_str = "ld.global$(nc).L2::256B$(suf) {$(reg_list)}, [\$$(npairs)];"
        cons = join(fill("=l", npairs), ",") * ",l"
        ft = LLVM.FunctionType(ret_struct, [i64])
        ia = LLVM.InlineAsm(ft, asm_str, cons, false)
        c = call!(builder, ft, ia, [addr_i64])
        _mark_call_readonly!(c)
        _copy_alias_md!(c, src_inst)
        for p in 1:npairs
            raw = extract_value!(builder, c, p - 1)
            v2 = bitcast!(builder, raw, v2f32)
            push!(lanes, extract_element!(builder, v2, ConstantInt(Int32(0))))
            push!(lanes, extract_element!(builder, v2, ConstantInt(Int32(1))))
        end
    end
    return lanes
end

function lower_ptx_streaming_mem!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                                  mod::LLVM.Module, entry::LLVM.Function)
    target = job.config.target
    cap = target.cap
    ptx = target.ptx
    native_v8 = (cap >= v"10.0" && ptx >= v"8.8")
    pack_f32x2 = STREAMING_PACK_F32X2[] || (target.backend === :llvmgpu && cap >= v"10.0")

    wo_scopes, caller_certified = _take_exported_scopes!(mod, "gpu.writeonly_streaming_scopes", entry.name)
    ro_scopes, _                = _take_exported_scopes!(mod, "gpu.readonly_l2_256b_scopes", entry.name)

    changed = false
    dl = mod.datalayout

    # --- Part A: Write-Only Streaming Stores (`st.global.L1::no_allocate.L2::cache_hint`) ---
    stride_cache = Dict{LLVM.Value,Any}()
    if !isempty(wo_scopes) && cap >= v"8.0" && ptx >= v"7.4"
        stores = LLVM.StoreInst[]
        for bb in entry.blocks, inst in bb.instructions
            inst isa LLVM.StoreInst || continue
            (inst.volatile || LLVM.isatomic(inst)) && continue
            ptr = inst.operands[2]
            LLVM.addrspace(ptr.value_type) == 1 || continue
            _inst_in_scopes(inst, wo_scopes) || continue
            (caller_certified || inst.alignment >= 32) || continue
            val_ty = inst.operands[1].value_type
            info = _ptx_mem_type_info(val_ty, cap, ptx)
            info === nothing && continue
            _, _, nlanes, _, split_half = info
            store_bytes = Int(LLVM.abi_size(dl, val_ty))
            if nlanes > 1
                req_align = split_half ? 16 : min(store_bytes, 32)
                inst.alignment >= req_align || continue
            end
            if store_bytes < 16
                s = _tidx_byte_stride(ptr, dl, stride_cache)
                if s isa Int && abs(s) > store_bytes
                    continue
                end
            end
            push!(stores, inst)
        end

        if !isempty(stores)
            i64 = LLVM.Int64Type()
            void_ty = LLVM.VoidType()

            paired_stores = Dict{LLVM.StoreInst, LLVM.StoreInst}()
            consumed_high = Set{LLVM.StoreInst}()
            if native_v8
                inst_pos = Dict{LLVM.Instruction, Int}()
                for bb in entry.blocks
                    for (idx, ins) in enumerate(bb.instructions)
                        inst_pos[ins] = idx
                    end
                end
                by_bb = Dict{LLVM.BasicBlock, Vector{LLVM.StoreInst}}()
                for st in stores
                    push!(get!(by_bb, LLVM.parent(st), LLVM.StoreInst[]), st)
                end
                for (bb, bb_stores) in by_bb
                    meta = [(st, _ptr_base_and_offset(st.operands[2], dl)...,
                             st.operands[1].value_type, _inst_scope_names(st)) for st in bb_stores]
                    for i in 1:length(meta)
                        st1, b1, off1, ty1, sc1 = meta[i]
                        st1 in consumed_high && continue
                        haskey(paired_stores, st1) && continue
                        Int(LLVM.abi_size(dl, ty1)) == 16 || continue
                        st1.alignment >= 32 || continue
                        (off1 & 31) == 0 || continue
                        for j in 1:length(meta)
                            i == j && continue
                            st2, b2, off2, ty2, sc2 = meta[j]
                            st2 in consumed_high && continue
                            haskey(paired_stores, st2) && continue
                            b1 == b2 && ty1 == ty2 && sc1 == sc2 && off2 == off1 + 16 || continue
                            p1, p2 = inst_pos[st1], inst_pos[st2]
                            lo_p, hi_p = min(p1, p2), max(p1, p2)
                            safe = true
                            for (k, ins) in enumerate(bb.instructions)
                                (lo_p < k < hi_p) || continue
                                if ins isa LLVM.StoreInst || ins isa LLVM.LoadInst
                                    ins_sc = _inst_scope_names(ins)
                                    if ins_sc === nothing || any(in(sc1), ins_sc)
                                        safe = false
                                        break
                                    end
                                elseif ins isa LLVM.FenceInst || ins isa LLVM.AtomicRMWInst ||
                                   ins isa LLVM.AtomicCmpXchgInst ||
                                   (ins isa LLVM.CallInst && !startswith(
                                       (ins.called_operand isa LLVM.Function ? ins.called_operand.name : ""),
                                       "llvm.assume") &&
                                    (LLVM.effective_memory_effects(ins) & _argument_memory_mask()).access != :none)
                                    safe = false
                                    break
                                end
                            end
                            safe || continue
                            paired_stores[st1] = st2
                            push!(consumed_high, st2)
                            break
                        end
                    end
                end
            end

            @dispose builder=IRBuilder() begin
                entry_bb = first(entry.blocks)
                insert_pt = first(entry_bb.instructions)
                for inst in entry_bb.instructions
                    if !(inst isa LLVM.AllocaInst)
                        insert_pt = inst
                        break
                    end
                end
                position!(builder, LLVM.before(insert_pt))
                pol_ft = LLVM.FunctionType(i64, LLVMType[])
                pol_asm = LLVM.InlineAsm(pol_ft,
                                         "createpolicy.fractional.L2::evict_first.b64 \$0, 1.0;",
                                         "=l", false)
                pol_ef = call!(builder, pol_ft, pol_asm, LLVM.Value[])
                _mark_call_readnone!(pol_ef)

                inst_pos = Dict{LLVM.Instruction, Int}()
                for bb in entry.blocks
                    for (idx, ins) in enumerate(bb.instructions)
                        inst_pos[ins] = idx
                    end
                end

                for st in stores
                    st in consumed_high && continue
                    if haskey(paired_stores, st)
                        st_hi = paired_stores[st]
                        val_lo = st.operands[1]
                        val_hi = st_hi.operands[1]
                        ptr_lo = st.operands[2]
                        val_ty = val_lo.value_type
                        el = val_ty.element_type
                        half_n = Int(val_ty.length)
                        nlanes = 2 * half_n
                        anchor = inst_pos[st] >= inst_pos[st_hi] ? st : st_hi
                        position!(builder, LLVM.before(anchor))
                        addr_i64 = ptrtoint!(builder, ptr_lo, i64)
                        lanes = LLVM.Value[]
                        for k in 1:half_n
                            push!(lanes, extract_element!(builder, val_lo, ConstantInt(Int32(k - 1))))
                        end
                        for k in 1:half_n
                            push!(lanes, extract_element!(builder, val_hi, ConstantInt(Int32(k - 1))))
                        end
                        if pack_f32x2 && el == LLVM.FloatType() && nlanes == 8
                            _emit_f32x2_packed_store!(builder, addr_i64, lanes, pol_ef, st)
                        else
                            suf = el == LLVM.FloatType()  ? ".v8.f32" :
                                  el == LLVM.Int32Type()  ? ".v8.b32" :
                                  el == LLVM.DoubleType() ? ".v4.f64" : ".v4.b64"
                            con = el == LLVM.FloatType()  ? "f" :
                                  el == LLVM.Int32Type()  ? "r" :
                                  el == LLVM.DoubleType() ? "d" : "l"
                            reg_list = join(["\$$k" for k in 1:nlanes], ", ")
                            pol_idx = nlanes + 1
                            asm_str = "st.global.L1::no_allocate.L2::cache_hint$(suf) [\$0], {$(reg_list)}, \$$(pol_idx);"
                            cons = "l," * join(fill(con, nlanes), ",") * ",l"
                            ft = LLVM.FunctionType(void_ty, LLVMType[i64, fill(el, nlanes)..., i64])
                            ia = LLVM.InlineAsm(ft, asm_str, cons, true)
                            c = call!(builder, ft, ia, LLVM.Value[addr_i64, lanes..., pol_ef])
                            _copy_alias_md!(c, st)
                        end
                        erase!(st)
                        erase!(st_hi)
                        changed = true
                        continue
                    end

                    val = st.operands[1]
                    ptr = st.operands[2]
                    val_ty = val.value_type
                    suf, con, nlanes, lane_ty, split_half = _ptx_mem_type_info(val_ty, cap, ptx)

                    position!(builder, LLVM.before(st))
                    addr_i64 = ptrtoint!(builder, ptr, i64)

                    if nlanes == 1
                        asm_str = "st.global.L1::no_allocate.L2::cache_hint$(suf) [\$0], \$1, \$2;"
                        ft = LLVM.FunctionType(void_ty, [i64, lane_ty, i64])
                        ia = LLVM.InlineAsm(ft, asm_str, "l,$(con),l", true)
                        c = call!(builder, ft, ia, [addr_i64, val, pol_ef])
                        _copy_alias_md!(c, st)
                    elseif !split_half
                        lanes = LLVM.Value[extract_element!(builder, val, ConstantInt(Int32(k - 1)))
                                           for k in 1:nlanes]
                        if pack_f32x2 && lane_ty == LLVM.FloatType() && nlanes in (2, 4, 8)
                            _emit_f32x2_packed_store!(builder, addr_i64, lanes, pol_ef, st)
                        else
                            reg_list = join(["\$$k" for k in 1:nlanes], ", ")
                            pol_idx = nlanes + 1
                            asm_str = "st.global.L1::no_allocate.L2::cache_hint$(suf) [\$0], {$(reg_list)}, \$$(pol_idx);"
                            cons = "l," * join(fill(con, nlanes), ",") * ",l"
                            ft = LLVM.FunctionType(void_ty, LLVMType[i64, fill(lane_ty, nlanes)..., i64])
                            ia = LLVM.InlineAsm(ft, asm_str, cons, true)
                            c = call!(builder, ft, ia, LLVM.Value[addr_i64, lanes..., pol_ef])
                            _copy_alias_md!(c, st)
                        end
                    else
                        half = nlanes ÷ 2
                        half_suf = half == 4 ? (lane_ty == LLVM.FloatType() ? ".v4.f32" : ".v4.b32") :
                                               (lane_ty == LLVM.DoubleType() ? ".v2.f64" : ".v2.b64")
                        reg_list = join(["\$$k" for k in 1:half], ", ")
                        pol_idx = half + 1
                        cons = "l," * join(fill(con, half), ",") * ",l"
                        ft = LLVM.FunctionType(void_ty, LLVMType[i64, fill(lane_ty, half)..., i64])
                        for part in 0:1
                            lanes = LLVM.Value[extract_element!(builder, val, ConstantInt(Int32(part * half + k - 1)))
                                               for k in 1:half]
                            off_str = part == 0 ? "[\$0]" : "[\$0+16]"
                            asm_str = "st.global.L1::no_allocate.L2::cache_hint$(half_suf) $(off_str), {$(reg_list)}, \$$(pol_idx);"
                            ia = LLVM.InlineAsm(ft, asm_str, cons, true)
                            c = call!(builder, ft, ia, LLVM.Value[addr_i64, lanes..., pol_ef])
                            _copy_alias_md!(c, st)
                        end
                    end
                    erase!(st)
                    changed = true
                end
            end
        end
    end

    # --- Part B: Unit-Stride Read-Only `L2::256B` Loads (`ld.global[.nc].L2::256B`) ---
    if !isempty(ro_scopes) && cap >= v"9.0" && ptx >= v"7.4"
        loads = LLVM.LoadInst[]
        for bb in entry.blocks, inst in bb.instructions
            inst isa LLVM.LoadInst || continue
            (inst.volatile || LLVM.isatomic(inst)) && continue
            ptr = inst.operands[1]
            LLVM.addrspace(ptr.value_type) == 1 || continue
            _inst_in_scopes(inst, ro_scopes) || continue
            val_ty = inst.value_type
            info = _ptx_mem_type_info(val_ty, cap, ptx)
            info === nothing && continue
            _, _, nlanes, _, split_half = info
            load_bytes = Int(LLVM.abi_size(dl, val_ty))
            if nlanes > 1
                req_align = split_half ? 16 : min(load_bytes, 32)
                inst.alignment >= req_align || continue
            end
            s = _tidx_byte_stride(ptr, dl, stride_cache)
            (s isa Int && (abs(s) == load_bytes ||
                           (load_bytes in (8, 16) && abs(s) == 2 * load_bytes))) || continue
            push!(loads, inst)
        end

        if !isempty(loads)
            i64 = LLVM.Int64Type()

            paired_loads = Dict{LLVM.LoadInst, LLVM.LoadInst}()
            consumed_high_ld = Set{LLVM.LoadInst}()
            if native_v8
                inst_pos = Dict{LLVM.Instruction, Int}()
                for bb in entry.blocks
                    for (idx, ins) in enumerate(bb.instructions)
                        inst_pos[ins] = idx
                    end
                end
                by_bb = Dict{LLVM.BasicBlock, Vector{LLVM.LoadInst}}()
                for ld in loads
                    push!(get!(by_bb, LLVM.parent(ld), LLVM.LoadInst[]), ld)
                end
                for (bb, bb_loads) in by_bb
                    meta = [(ld, _ptr_base_and_offset(ld.operands[1], dl)...,
                             ld.value_type, _inst_scope_names(ld),
                             haskey(LLVM.metadata(ld), LLVM.MD_invariant_load)) for ld in bb_loads]
                    for i in 1:length(meta)
                        ld1, b1, off1, ty1, sc1, inv1 = meta[i]
                        ld1 in consumed_high_ld && continue
                        haskey(paired_loads, ld1) && continue
                        Int(LLVM.abi_size(dl, ty1)) == 16 || continue
                        ld1.alignment >= 32 || continue
                        (off1 & 31) == 0 || continue
                        for j in 1:length(meta)
                            i == j && continue
                            ld2, b2, off2, ty2, sc2, inv2 = meta[j]
                            ld2 in consumed_high_ld && continue
                            haskey(paired_loads, ld2) && continue
                            b1 == b2 && ty1 == ty2 && sc1 == sc2 && inv1 == inv2 && off2 == off1 + 16 || continue
                            ptr_lo = ld1.operands[1]
                            if inst_pos[ld2] < inst_pos[ld1]
                                if ptr_lo isa LLVM.Instruction && LLVM.parent(ptr_lo) == bb &&
                                   inst_pos[ptr_lo] >= inst_pos[ld2]
                                    continue
                                end
                            end
                            paired_loads[ld1] = ld2
                            push!(consumed_high_ld, ld2)
                            break
                        end
                    end
                end
            end

            inst_pos = Dict{LLVM.Instruction, Int}()
            for bb in entry.blocks
                for (idx, ins) in enumerate(bb.instructions)
                    inst_pos[ins] = idx
                end
            end

            @dispose builder=IRBuilder() begin
                for ld in loads
                    ld in consumed_high_ld && continue
                    if haskey(paired_loads, ld)
                        ld_hi = paired_loads[ld]
                        ptr_lo = ld.operands[1]
                        val_ty = ld.value_type
                        el = val_ty.element_type
                        half_n = Int(val_ty.length)
                        nlanes = 2 * half_n
                        is_inv = haskey(LLVM.metadata(ld), LLVM.MD_invariant_load)
                        nc = is_inv ? ".nc" : ""
                        anchor = inst_pos[ld] <= inst_pos[ld_hi] ? ld : ld_hi
                        position!(builder, LLVM.before(anchor))
                        addr_i64 = ptrtoint!(builder, ptr_lo, i64)

                        lanes = if pack_f32x2 && el == LLVM.FloatType() && nlanes == 8
                            _emit_f32x2_packed_load!(builder, addr_i64, 8, nc, ld)
                        else
                            suf = el == LLVM.FloatType()  ? ".v8.f32" :
                                  el == LLVM.Int32Type()  ? ".v8.b32" :
                                  el == LLVM.DoubleType() ? ".v4.f64" : ".v4.b64"
                            con = el == LLVM.FloatType()  ? "f" :
                                  el == LLVM.Int32Type()  ? "r" :
                                  el == LLVM.DoubleType() ? "d" : "l"
                            ret_struct = LLVM.StructType(fill(el, nlanes))
                            reg_list = join(["\$$(k - 1)" for k in 1:nlanes], ", ")
                            asm_str = "ld.global$(nc).L2::256B$(suf) {$(reg_list)}, [\$$(nlanes)];"
                            cons = join(fill("=$(con)", nlanes), ",") * ",l"
                            ft = LLVM.FunctionType(ret_struct, [i64])
                            ia = LLVM.InlineAsm(ft, asm_str, cons, false)
                            c = call!(builder, ft, ia, [addr_i64])
                            _mark_call_readonly!(c)
                            _copy_alias_md!(c, ld)
                            LLVM.Value[extract_value!(builder, c, k - 1) for k in 1:nlanes]
                        end

                        vec_lo = LLVM.UndefValue(val_ty)
                        vec_hi = LLVM.UndefValue(val_ty)
                        for k in 1:half_n
                            vec_lo = insert_element!(builder, vec_lo, lanes[k],          ConstantInt(Int32(k - 1)))
                            vec_hi = insert_element!(builder, vec_hi, lanes[half_n + k], ConstantInt(Int32(k - 1)))
                        end
                        replace_uses!(ld, vec_lo)
                        replace_uses!(ld_hi, vec_hi)
                        erase!(ld)
                        erase!(ld_hi)
                        changed = true
                        continue
                    end

                    ptr = ld.operands[1]
                    val_ty = ld.value_type
                    suf, con, nlanes, lane_ty, split_half = _ptx_mem_type_info(val_ty, cap, ptx)
                    is_inv = haskey(LLVM.metadata(ld), LLVM.MD_invariant_load)
                    nc = is_inv ? ".nc" : ""

                    position!(builder, LLVM.before(ld))
                    addr_i64 = ptrtoint!(builder, ptr, i64)

                    if nlanes == 1
                        asm_str = "ld.global$(nc).L2::256B$(suf) \$0, [\$1];"
                        ft = LLVM.FunctionType(lane_ty, [i64])
                        ia = LLVM.InlineAsm(ft, asm_str, "=$(con),l", false)
                        c = call!(builder, ft, ia, [addr_i64])
                        _mark_call_readonly!(c)
                        _copy_alias_md!(c, ld)
                        replace_uses!(ld, c)
                    elseif !split_half
                        if pack_f32x2 && lane_ty == LLVM.FloatType() && nlanes in (2, 4, 8)
                            lanes = _emit_f32x2_packed_load!(builder, addr_i64, nlanes, nc, ld)
                            vec = LLVM.UndefValue(val_ty)
                            for k in 1:nlanes
                                vec = insert_element!(builder, vec, lanes[k], ConstantInt(Int32(k - 1)))
                            end
                            replace_uses!(ld, vec)
                        else
                            ret_struct = LLVM.StructType(fill(lane_ty, nlanes))
                            reg_list = join(["\$$(k - 1)" for k in 1:nlanes], ", ")
                            asm_str = "ld.global$(nc).L2::256B$(suf) {$(reg_list)}, [\$$(nlanes)];"
                            cons = join(fill("=$(con)", nlanes), ",") * ",l"
                            ft = LLVM.FunctionType(ret_struct, [i64])
                            ia = LLVM.InlineAsm(ft, asm_str, cons, false)
                            c = call!(builder, ft, ia, [addr_i64])
                            _mark_call_readonly!(c)
                            _copy_alias_md!(c, ld)
                            vec = LLVM.UndefValue(val_ty)
                            for k in 1:nlanes
                                el = extract_value!(builder, c, k - 1)
                                vec = insert_element!(builder, vec, el, ConstantInt(Int32(k - 1)))
                            end
                            replace_uses!(ld, vec)
                        end
                    else
                        half = nlanes ÷ 2
                        half_suf = half == 4 ? (lane_ty == LLVM.FloatType() ? ".v4.f32" : ".v4.b32") :
                                               (lane_ty == LLVM.DoubleType() ? ".v2.f64" : ".v2.b64")
                        ret_struct = LLVM.StructType(fill(lane_ty, half))
                        reg_list = join(["\$$(k - 1)" for k in 1:half], ", ")
                        cons = join(fill("=$(con)", half), ",") * ",l"
                        ft = LLVM.FunctionType(ret_struct, [i64])
                        vec = LLVM.UndefValue(val_ty)
                        for part in 0:1
                            off_str = part == 0 ? "[\$$(half)]" : "[\$$(half)+16]"
                            asm_str = "ld.global$(nc).L2::256B$(half_suf) {$(reg_list)}, $(off_str);"
                            ia = LLVM.InlineAsm(ft, asm_str, cons, false)
                            c = call!(builder, ft, ia, [addr_i64])
                            _mark_call_readonly!(c)
                            _copy_alias_md!(c, ld)
                            for k in 1:half
                                el = extract_value!(builder, c, k - 1)
                                vec = insert_element!(builder, vec, el, ConstantInt(Int32(part * half + k - 1)))
                            end
                        end
                        replace_uses!(ld, vec)
                    end
                    erase!(ld)
                    changed = true
                end
            end
        end
    end

    return changed
end

# mirrors `NVPTXCompileOptions` from libnvptx.h
struct NVPTXCompileOptions
    cpu::Cstring
    ptx_major::Cuint
    ptx_minor::Cuint
    is_64bit::Cint
    opt_level::Cint
    fma_contraction::Cint
    verbose::Cint
end

const LLVMGPU_LIB_PATH = Ref{String}("")
const LLVMGPU_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const LLVMGPU_CONTRACTS_PRODUCTS = Ref(true)    # the library takes this once, for all kernels
const LLVMGPU_LOCK = ReentrantLock()
const LLVMGPU_CL_INITIALIZED = Ref{Bool}(false)

function _find_llvmgpu_path()::Union{Nothing,String}
    if haskey(ENV, "GPUCOMPILER_LIBLLVMGPU_PATH")
        p = strip(ENV["GPUCOMPILER_LIBLLVMGPU_PATH"])
        return (!isempty(p) && isfile(p)) ? String(p) : nothing
    end
    p = LLVMGPU_LIB_PATH[]
    if !isempty(p) && isfile(p)
        return p
    end
    if isavailable(LLVMGPU_jll) && Base.invokelatest(LLVMGPU_jll.is_available)
        jll_path = try
            Base.invokelatest(() -> LLVMGPU_jll.libLLVMGPU_path)
        catch
            try
                Base.invokelatest(() -> LLVMGPU_jll.libLLVMGPU)
            catch
                nothing
            end
        end
        if jll_path isa AbstractString && isfile(jll_path)
            return String(jll_path)
        end
    end
    libname = "libLLVMGPU." * Libdl.dlext
    for depot in Base.DEPOT_PATH
        art_root = joinpath(depot, "artifacts")
        isdir(art_root) || continue
        for entry in readdir(art_root)
            for subdir in ("lib", "bin")
                cand = joinpath(art_root, entry, subdir, libname)
                isfile(cand) && return cand
            end
        end
    end
    return nothing
end

function _ensure_llvmgpu(path::Union{Nothing,String}=_find_llvmgpu_path();
                         contracts_products::Bool=true)
    h = LLVMGPU_HANDLE[]
    h != C_NULL && return h
    Base.@lock LLVMGPU_LOCK begin
        h = LLVMGPU_HANDLE[]
        h != C_NULL && return h
        (path !== nothing && isfile(path)) ||
            error("libLLVMGPU shared library not found; set ENV[\"GPUCOMPILER_LIBLLVMGPU_PATH\"] or load LLVMGPU_jll.")
        h = Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL)
        for sym in (:LLVMInitializeNVPTXTargetInfo, :LLVMInitializeNVPTXTarget,
                    :LLVMInitializeNVPTXTargetMC, :LLVMInitializeNVPTXAsmPrinter)
            ccall(Libdl.dlsym(h, sym), Cvoid, ())
        end
        # Disable legacy CodeGen LSR once on this RTLD_LOCAL library handle so
        # `LLVMTargetMachineEmitToMemoryBuffer` never forces LSR globally; per-module
        # `PassBuilder` (`LLVMRunPasses`) then controls `loop-reduce` strictly per job!
        argv = String["llvmgpu", "-nvptx-fma-level=$(contracts_products ? 2 : 0)", "-disable-lsr"]
        cargs = [Base.unsafe_convert(Cstring, s) for s in argv]
        err_ref = Ref{Cstring}(C_NULL)
        fn = Libdl.dlsym(h, :LLVMParseCommandLineOptionsWithError; throw_error=false)
        GC.@preserve argv cargs begin
            if fn !== nothing
                ccall(fn, Cint, (Cint, Ptr{Cstring}, Cstring, Ref{Cstring}),
                      length(cargs), pointer(cargs), C_NULL, err_ref)
                if err_ref[] != C_NULL
                    ccall(Libdl.dlsym(h, :LLVMDisposeMessage), Cvoid, (Cstring,), err_ref[])
                end
            else
                ccall(Libdl.dlsym(h, :LLVMParseCommandLineOptions), Cvoid,
                      (Cint, Ptr{Cstring}, Cstring), length(cargs), pointer(cargs), C_NULL)
            end
        end
        LLVMGPU_CL_INITIALIZED[] = true
        LLVMGPU_CONTRACTS_PRODUCTS[] = contracts_products
        LLVMGPU_HANDLE[] = h
        return h
    end
end

# Compile LLVM bitcode through external `libLLVMGPU` with a target-aware TargetMachine
# and strictly per-module PassBuilder LSR control (zero process-global `cl::opt` poisoning).
function llvmgpu_codegen(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                         mod::LLVM.Module;
                         passes::Union{Nothing,String}=nothing,
                         dump_ir_path::Union{Nothing,String}=nothing)
    path = _find_llvmgpu_path()
    h = _ensure_llvmgpu(path)
    if job.config.debug_level == 0
        LLVM.strip_debuginfo!(mod)
    end
    bc = bitcode(mod)
    target = job.config.target
    triple = llvm_triple(target)
    cpu = cpu_name(target)
    features = "+ptx$(target.ptx.major)$(target.ptx.minor)"
    eff_passes = if passes !== nothing
        passes
    elseif !target.lsr
        ""
    else
        target.llvmgpu_mid_o3 ? "default<O3>,function(loop(loop-reduce))" :
                                "function(loop(loop-reduce))"
    end

    Base.@lock LLVMGPU_LOCK begin
        ctx = ccall(Libdl.dlsym(h, :LLVMContextCreate), Ptr{Cvoid}, ())
        mod23 = Ref{Ptr{Cvoid}}(C_NULL)
        tm = C_NULL
        pb_opts = C_NULL
        out_buf = Ref{Ptr{Cvoid}}(C_NULL)
        try
            in_buf = GC.@preserve bc begin
                ccall(Libdl.dlsym(h, :LLVMCreateMemoryBufferWithMemoryRange),
                      Ptr{Cvoid}, (Ptr{UInt8}, Csize_t, Cstring, Cint),
                      pointer(bc), Csize_t(length(bc)), "gpucompiler.bc", Cint(0))
            end
            status = try
                ccall(Libdl.dlsym(h, :LLVMParseBitcodeInContext2),
                      Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Ptr{Cvoid}}),
                      ctx, in_buf, mod23)
            finally
                ccall(Libdl.dlsym(h, :LLVMDisposeMemoryBuffer), Cvoid, (Ptr{Cvoid},), in_buf)
            end
            status == 0 || error("libLLVMGPU failed to parse bitcode")

            tref = Ref{Ptr{Cvoid}}(C_NULL)
            errmsg = Ref{Cstring}(C_NULL)
            st = ccall(Libdl.dlsym(h, :LLVMGetTargetFromTriple),
                       Cint, (Cstring, Ref{Ptr{Cvoid}}, Ref{Cstring}),
                       triple, tref, errmsg)
            if st != 0
                msg = errmsg[] != C_NULL ? unsafe_string(errmsg[]) : "unknown"
                errmsg[] != C_NULL && ccall(Libdl.dlsym(h, :LLVMDisposeMessage), Cvoid, (Cstring,), errmsg[])
                error("libLLVMGPU LLVMGetTargetFromTriple($triple) failed: $msg")
            end

            tm = ccall(Libdl.dlsym(h, :LLVMCreateTargetMachine),
                       Ptr{Cvoid}, (Ptr{Cvoid}, Cstring, Cstring, Cstring, Cint, Cint, Cint),
                       tref[], triple, cpu, features, Cint(3), Cint(0), Cint(0))
            tm != C_NULL || error("libLLVMGPU failed to create TargetMachine($triple, $cpu, $features)")

            if !isempty(eff_passes)
                pb_opts = ccall(Libdl.dlsym(h, :LLVMCreatePassBuilderOptions), Ptr{Cvoid}, ())
                err = ccall(Libdl.dlsym(h, :LLVMRunPasses),
                            Ptr{Cvoid}, (Ptr{Cvoid}, Cstring, Ptr{Cvoid}, Ptr{Cvoid}),
                            mod23[], eff_passes, tm, pb_opts)
                if err != C_NULL
                    msg_c = ccall(Libdl.dlsym(h, :LLVMGetErrorMessage), Cstring, (Ptr{Cvoid},), err)
                    msg = unsafe_string(msg_c)
                    ccall(Libdl.dlsym(h, :LLVMDisposeErrorMessage), Cvoid, (Cstring,), msg_c)
                    error("libLLVMGPU LLVMRunPasses($eff_passes) failed: $msg")
                end
            end

            if dump_ir_path !== nothing
                ir_c = ccall(Libdl.dlsym(h, :LLVMPrintModuleToString), Cstring, (Ptr{Cvoid},), mod23[])
                try
                    open(dump_ir_path, "w") do io
                        write(io, unsafe_string(ir_c))
                    end
                finally
                    ccall(Libdl.dlsym(h, :LLVMDisposeMessage), Cvoid, (Cstring,), ir_c)
                end
            end

            errmsg[] = C_NULL
            st2 = ccall(Libdl.dlsym(h, :LLVMTargetMachineEmitToMemoryBuffer),
                        Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Ref{Cstring}, Ref{Ptr{Cvoid}}),
                        tm, mod23[], Cint(0), errmsg, out_buf)
            if st2 != 0
                msg = errmsg[] != C_NULL ? unsafe_string(errmsg[]) : "unknown"
                errmsg[] != C_NULL && ccall(Libdl.dlsym(h, :LLVMDisposeMessage), Cvoid, (Cstring,), errmsg[])
                error("libLLVMGPU EmitToMemoryBuffer($cpu, $features) failed: $msg")
            end

            ptr = ccall(Libdl.dlsym(h, :LLVMGetBufferStart), Ptr{UInt8}, (Ptr{Cvoid},), out_buf[])
            len = ccall(Libdl.dlsym(h, :LLVMGetBufferSize), Csize_t, (Ptr{Cvoid},), out_buf[])
            return unsafe_string(ptr, Int(len))
        finally
            out_buf[] != C_NULL && ccall(Libdl.dlsym(h, :LLVMDisposeMemoryBuffer), Cvoid, (Ptr{Cvoid},), out_buf[])
            pb_opts != C_NULL && ccall(Libdl.dlsym(h, :LLVMDisposePassBuilderOptions), Cvoid, (Ptr{Cvoid},), pb_opts)
            tm != C_NULL && ccall(Libdl.dlsym(h, :LLVMDisposeTargetMachine), Cvoid, (Ptr{Cvoid},), tm)
            mod23[] != C_NULL && ccall(Libdl.dlsym(h, :LLVMDisposeModule), Cvoid, (Ptr{Cvoid},), mod23[])
            ctx != C_NULL && ccall(Libdl.dlsym(h, :LLVMContextDispose), Cvoid, (Ptr{Cvoid},), ctx)
        end
    end
end

@unlocked function mcgen(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                         mod::LLVM.Module, format=LLVM.CodeGenFileType.Assembly)
    target = job.config.target
    target.fuse_products && forbid_contraction!(mod)
    if target.backend === :nvvm
        if format == LLVM.CodeGenFileType.Object
            return nvvm_codegen(job, mod; lto=true)
        end
        return String(nvvm_codegen(job, mod; lto=false))
    end
    if format != LLVM.CodeGenFileType.Assembly
        error("""The NVPTX/LLVMGPU back-end only emits PTX assembly;
                 object code (LTO-IR) requires the NVVM back-end (`backend=:nvvm`).""")
    end
    if target.backend === :llvmgpu
        if _find_llvmgpu_path() === nothing
            @warn "libLLVMGPU shared library not found (set ENV[\"GPUCOMPILER_LIBLLVMGPU_PATH\"] or load LLVMGPU_jll); falling back to :nvptx back-end." maxlog=1
        else
            contracts = contracts_products(target)
            _ensure_llvmgpu(; contracts_products=contracts)
            LLVMGPU_CONTRACTS_PRODUCTS[] == contracts && return llvmgpu_codegen(job, mod)
            @warn "libLLVMGPU was loaded for kernels that $(contracts ? "don't " : "")let the back-end fuse products, so the :nvptx back-end compiles this one: $(job.source)"
        end
    end

    if !isavailable(NVPTX_LLVM_Backend_jll) || !Base.invokelatest(NVPTX_LLVM_Backend_jll.is_available)
        error("NVPTX LLVM back-end not loaded; cannot compile to PTX.")
    end
    backend = ExternalBackend(NVPTX_LLVM_Backend_jll.libnvptx, "NVPTX")

    # the back-end derives the triple and datalayout from these options; unlike `llc`,
    # it rejects unknown processors and PTX versions instead of silently falling back.
    # FMA contraction is requested as `-nvptx-fma-level=1` was: match nvcc by leaving
    # eligible multiply-add pairs contractible for ptxas, unless the target disables it.
    cpu = cpu_name(target)
    ptx = GC.@preserve cpu begin
        options = Ref(NVPTXCompileOptions(Base.unsafe_convert(Cstring, cpu),
                                          target.ptx.major, target.ptx.minor,
                                          Int === Int64, #=opt_level=# 2,
                                          contracts_products(target), #=verbose=# true))
        external_compile(backend, bitcode(mod), options,
                         "Failed to compile to PTX with the NVPTX back-end")
    end
    return String(ptx)
end


## NVVM back-end

# the options for a job, and the architecture they target
function nvvm_options(@nospecialize(job::CompilerJob{PTXCompilerTarget}); explicit_divisions::Bool=false)
    target = job.config.target
    arch = replace(cpu_name(target), "sm_" => "compute_")

    # earlier versions ignore the synchronization scope and ordering of `atomicrmw`
    if NVVM.toolkit_version() < v"13.5"
        error("""The NVVM back-end requires libNVVM from CUDA 13.5 or later.
                 Earlier versions miscompile atomic operations.""")
    end

    # libNVVM reads bitcode from LLVM 7 for older architectures, unless `-nvvm-latest`
    # selects its current LLVM, which Blackwell and later use by default
    options = ["-arch=$arch", "-opt=3"]
    reader = NVVM.llvm_version(arch)
    if reader === nothing
        error("libNVVM does not support $arch.")
    elseif reader < LLVM.version().major
        push!(options, "-nvvm-latest")
    end

    # options that tune libNVVM's passes (`-Xopt`, `-Xllc`, `-aggressive-inline`, ...) must
    # never be passed here: libNVVM keeps them for the rest of the process, so they would
    # leak into the compilation of every later job.

    # Decoupled FP32 flags: ftz, prec_div, prec_sqrt independently of fastmath.
    if target.ftz
        push!(options, "-ftz=1")
    end
    if target.fastmath
        append!(options, ["-prec-div=0", "-prec-sqrt=0"])
    else
        push!(options, target.prec_div <= 1 && !explicit_divisions ? "-prec-div=0" : "-prec-div=1")
        push!(options, target.prec_sqrt ? "-prec-sqrt=1" : "-prec-sqrt=0")
    end
    contracts_products(target) || push!(options, "-fma=0")

    # the debug info itself comes from the module's metadata (see `llvm_debug_info`), so
    # these flags only mirror what `nvcc -lineinfo` and `nvcc -G` pass to libNVVM's `cicc`.
    # unlike `-G`, we don't add `-opt=0`: NVPTX also emits debug info for optimized code.
    if job.config.debug_level == 1
        push!(options, "-generate-line-info")
    elseif job.config.debug_level >= 2
        push!(options, "-g")
    end
    return options, arch
end

function nvvm_codegen(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module;
                      lto::Bool)
    target = job.config.target
    if job.config.optimize && job.config.opt_level >= 1
        optimize_nvvm!(mod, target)
    end
    if job.config.debug_level == 0
        LLVM.strip_debuginfo!(mod)
    end
    legalize_nvvm!(mod; lto)
    options, arch = nvvm_options(job; explicit_divisions=haskey(mod.metadata, "gpucompiler.explicit_divisions"))
    lto && push!(options, "-gen-lto")

    input = bitcode(mod)
    prog = NVVM.Program()
    output = try
        NVVM.add!(prog, input)
        NVVM.compile(prog, options)
    catch err
        err isa NVVM.NVVMError || rethrow()
        path, = dump_failure(".bc" => input)
        error(sprint(showerror, err) *
              "\nIf you think this is a bug, please file an issue and attach $(path).")
    finally
        finalize(prog)
    end

    if !lto
        # libNVVM silently turns calls to intrinsics it doesn't know into calls to external
        # functions, which then fail to link
        unknown = unique(m.captures[1] for m in eachmatch(r"\.extern \.func[^\n]*?\b(llvm\.[\w.]+)",
                                                         String(copy(output))))
        if !isempty(unknown)
            path, = dump_failure(".bc" => input)
            error("libNVVM does not support the intrinsics $(join(unknown, ", ")).\n" *
                  "If you think this is a bug, please file an issue and attach $(path).")
        end
    end

    return output
end

# Julia's loops typically have bounds checks, which add an exit to `noreturn` error
# reporting code. In loops with such an extra exit, libNVVM can keep computing the address
# from the induction variable (`base + i * stride`, a 64-bit multiply) in every iteration,
# where NVPTX's code generator strength-reduces it into an incremented pointer. Running
# LLVM's loop strength reduction before libNVVM recovers that. Without NVPTX's target
# machine it uses LLVM's default cost model, which measured as a net win.
#
# IR sinking would gain a few percent more on some kernels, but is deliberately not run: it
# can move many instructions into the join after a branch (e.g. an inlined `sin` with a slow
# path), keeping their operands live across both paths, and raise register use enough that
# launches of large blocks that work with NVPTX fail.
function optimize_nvvm!(mod::LLVM.Module, target::PTXCompilerTarget=PTXCompilerTarget(cap=v"7.0"))
    # Selective LSR: skip on loops that carry values between iterations (`lsr=false`)
    target.lsr || return mod
    @dispose pb=PassBuilder() begin
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, LoopPassManager()) do lpm
                add!(lpm, LoopStrengthReducePass())
            end
        end
        run!(pb, mod)
    end
    return mod
end

# make a module acceptable to libNVVM, which otherwise accepts the same IR as NVPTX
function legalize_nvvm!(mod::LLVM.Module; lto::Bool=false)
    lower_approx_math!(mod)

    # libNVVM requires a version, which libraries like libdevice carry, possibly repeatedly.
    # a module with debug info also needs the version of the debug metadata, or libNVVM
    # rejects it as soon as it's asked to emit debug info (`-g`, `-generate-line-info`).
    versions = get!(mod.metadata, "nvvmir.version")
    if haskey(mod.metadata, "llvm.dbg.cu") && !isempty(mod.metadata["llvm.dbg.cu"].operands)
        (; ir, dbg) = NVVM.ir_version()
        empty!(versions.operands)
        push!(versions.operands,
              MDNode(Metadata[ConstantInt(Int32(ir.major)), ConstantInt(Int32(ir.minor)),
                              ConstantInt(Int32(dbg.major)), ConstantInt(Int32(dbg.minor))]))
    elseif isempty(versions.operands)
        push!(versions.operands,
              MDNode(Metadata[ConstantInt(Int32(2)), ConstantInt(Int32(0))]))
    end

    # NVIDIA's compilers declare the debug metadata version with the `Error` behavior, and
    # nvJitLink refuses to link modules whose flags have different behaviors, so LTO-IR
    # with Julia's `Warning` couldn't be linked with code from NVRTC or nvcc
    if haskey(mod.metadata, "llvm.module.flags")
        flags = mod.metadata["llvm.module.flags"].operands
        updated = map(collect(flags)) do flag
            _, key, val = flag.operands
            String(key) == "Debug Info Version" || return flag
            MDNode(Metadata[ConstantInt(Int32(1)), key, val]) # 1 = Error
        end
        empty!(flags)
        foreach(flag -> push!(flags, flag), updated)
    end

    # nvJitLink links LTO-IR as a whole program, dropping everything that isn't used,
    # including kernels that aren't referenced
    if lto
        kernels = filter(f -> f.callconv == LLVM.CallConv.PTXKernel, collect(mod.functions))
        union!(mod.used, kernels)
    end
    return mod
end

function llvm_debug_info(@nospecialize(job::CompilerJob{PTXCompilerTarget}))
    # allow overriding the debug info from CUDA.jl
    if job.config.target.debuginfo
        invoke(llvm_debug_info, Tuple{CompilerJob}, job)
    else
        LLVM.DebugEmissionKind.NoDebug
    end
end


## validation

# Atomic operations and fences come from many front-ends (CUDA.jl's atomic functions,
# UnsafeAtomics and Atomix, Enzyme, Julia's atomic intrinsics), so they are validated here,
# on the IR, rather than in any of them. The NVPTX back-end does not reject everything the
# target cannot run: it silently drops a system scope before sm_60, emits PTX that `ptxas`
# or the driver reject, or aborts the process. Validation runs after `lower_syncscopes!`, so
# the scopes are the ones NVPTX knows.
function validate_ir(job::CompilerJob{PTXCompilerTarget}, mod::LLVM.Module,
                     callers=IRCallers())
    errors = IRError[]
    dl = mod.datalayout
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        reason = if is_atomic_memop(inst)
            ptx_atomic_error(job, dl, inst)
        elseif inst isa LLVM.FenceInst
            ptx_syncscope_error(inst, "fence")
        else
            nothing
        end
        reason === nothing && continue
        push!(errors, (reason, backtrace(inst), string(inst)))
        record_callers!(callers, errors[end], inst)
    end
    return errors
end

# the synchronization scopes of NVPTX, as `lower_syncscopes!` leaves them. a cluster is a
# single block on targets without clusters, where NVPTX uses the block scope instead.
const PTX_SYNCSCOPES = ("singlethread", "block", "cluster", "device", "system")

ptx_syncscope_error(@nospecialize(inst::LLVM.Instruction), what="atomic operation") =
    inst.syncscope.name in PTX_SYNCSCOPES ? nothing :
    "$what with synchronization scope $(repr(inst.syncscope.name))"

# Why the target cannot run the atomic memory operation `inst`, or `nothing` if it can.
# Operations PTX has no instruction for (e.g. 8- and 16-bit read-modify-writes, most
# floating-point ones, or `fadd` on older devices) are fine: NVPTX expands them to
# compare-exchange loops.
function ptx_atomic_error(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                          dl::LLVM.DataLayout, @nospecialize(inst::LLVM.Instruction))
    target = job.config.target
    reason = ptx_syncscope_error(inst)
    reason === nothing || return reason
    system = inst.syncscope.name == "system"

    as = inst.pointer_operand.value_type.addrspace
    if !(as in (0, 1, 3, 7))
        return "atomic operation in address space $as (PTX only supports atomics on generic, global and shared memory)"
    end
    if as == 7 && (target.cap < v"9.0" || target.ptx < v"7.8")
        return "atomic operation on shared::cluster memory (requires compute capability 9.0 and PTX ISA 7.8)"
    end

    # (vectors aren't supported either: integer vectors crash NVPTX 23.1, and PTX only has
    # vector atomics for a few floating-point reductions)
    T = atomic_value_type(inst)
    bits = if T isa LLVM.IntegerType || T isa LLVM.FloatingPointType || T isa LLVM.PointerType
        Int(LLVM.bit_size(dl, T))
    end
    if !(bits in (8, 16, 32, 64) || (bits == 128 && T isa LLVM.IntegerType))
        return "atomic operation on a $(string(T)) value"
    end
    if bits == 128
        if target.cap < v"9.0" || target.ptx < v"8.3"
            return "128-bit atomic operation (requires compute capability 9.0 and PTX ISA 8.3)"
        end
        # (NVPTX emits `.sys` 128-bit atomics with PTX ISA 8.3, which `ptxas` rejects)
        if system && target.ptx < v"8.4"
            return "system-scope 128-bit atomic operation (requires PTX ISA 8.4)"
        end
    end
    if inst.alignment < bits ÷ 8
        return "atomic operation with alignment $(inst.alignment) (requires at least $(bits ÷ 8)-byte alignment)"
    end

    # loads and stores only take a scope from sm_70 on (before, they are volatile accesses,
    # bracketed by `membar`s that support every scope), and shared memory is only visible
    # within a block or cluster, so this only concerns read-modify-writes on other memory
    if system && (inst isa LLVM.AtomicRMWInst || inst isa LLVM.AtomicCmpXchgInst) &&
       !(as in (3, 7))
        if target.cap < v"6.0"
            return "system-scope atomic operation (requires compute capability 6.0; use device scope if system-wide atomicity is not required)"
        elseif !target.system_atomics
            return "system-scope atomic operation (not supported on this platform; use device scope if system-wide atomicity is not required)"
        end
    end

    return nvptx_atomic_error(inst)
end

# Why the NVPTX back-end cannot compile the atomic memory operation `inst`, although the
# target supports it, or `nothing` if it can. These work around bugs in the back-end, and
# should be revisited when updating it.
function nvptx_atomic_error(@nospecialize(inst::LLVM.Instruction))
    # NVPTX's instruction printer aborts on the ordering of the `atom.cas.b128` and
    # `atom.exch.b128` that it legalizes these to (LLVM 23.1, and main as of October 2026)
    T = atomic_value_type(inst)
    if (inst isa LLVM.LoadInst || inst isa LLVM.StoreInst) &&
       inst.ordering == LLVM.AtomicOrdering.SequentiallyConsistent &&
       T isa LLVM.IntegerType && T.width == 128
        return "sequentially-consistent 128-bit atomic load or store (not supported by the NVPTX back-end)"
    end
    return nothing
end


## atomics on local memory

# PTX only has atomic instructions, and atomic (relaxed, acquire or release) loads and
# stores, for global and shared memory, and for generic addresses of those. On the stack
# (local memory) they are undefined: Pascal GPUs fail with CUDA_ERROR_INVALID_ADDRESS_SPACE,
# which leaves the context unusable, and ptxas rejects the `atom.local` that NVPTX selects
# for a `cmpxchg` on an `alloca`. NVPTX only demotes `atomicrmw` on pointers it knows to be
# local, and only when optimizing.
#
# Atomics on the stack are common nonetheless, e.g., on objects that Julia's `AllocOpt`
# moved there, or in code from Enzyme, which accumulates into the shadow of an argument with
# an atomic when it cannot see where the argument points, e.g., to a stack slot of the
# caller (Enzyme.jl#428). Since no other thread can access a thread's stack, plain accesses
# behave the same, so `lower_local_atomics!`, like NVIDIA's libcu++:
# - replaces atomics on the thread's own memory by plain accesses;
# - checks at run time whether an atomic on a generic pointer that may point to the stack
#   does, and then performs the plain accesses instead (see `guard_local_atomic!`).
#
# `unordered` loads and stores aren't checked: Julia uses them for every access to a heap
# reference, and NVPTX only lowers them to instructions that local memory doesn't support
# (`ld.relaxed` and `st.relaxed`) from sm_70 on, which hasn't been seen to fail.

# Is `ptr` known to point to the thread's own memory?
ptx_thread_private(@nospecialize(ptr::LLVM.Value)) =
    ptr.value_type.addrspace == #=local=# 5 || is_thread_private(ptr)

# Can `ptr` point to local memory? Generic pointers can, unless every object they can be
# derived from is in another address space.
function ptx_may_be_local(@nospecialize(ptr::LLVM.Value))
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[ptr]
    while !isempty(worklist)
        val = pop!(worklist)
        val in seen && continue
        push!(seen, val)
        as = val.value_type.addrspace
        if as == #=local=# 5
            return true
        elseif as != #=generic=# 0 || val isa LLVM.GlobalVariable
            continue
        elseif val isa LLVM.GetElementPtrInst || val isa LLVM.BitCastInst ||
               val isa LLVM.AddrSpaceCastInst
            push!(worklist, val.operands[1])
        elseif val isa LLVM.ConstantExpr &&
               val.opcode in (LLVM.Opcode.GetElementPtr, LLVM.Opcode.BitCast,
                              LLVM.Opcode.AddrSpaceCast)
            push!(worklist, val.operands[1])
        elseif val isa LLVM.PHIInst
            append!(worklist, first.(val.incoming))
        elseif val isa LLVM.SelectInst
            push!(worklist, val.operands[2], val.operands[3])
        else
            return true
        end
    end
    return false
end

# Does the `!noalias.addrspace` metadata of `inst` rule out that it accesses local memory?
# `guard_local_atomic!` adds it to the atomic it keeps for other memory.
function excludes_local(@nospecialize(inst::LLVM.Instruction))
    haskey(inst.metadata, "noalias.addrspace") || return false
    md = inst.metadata["noalias.addrspace"]
    bounds = [convert(Int, Value(op)) % UInt32 for op in md.operands]
    # (pairs of half-open ranges, which can wrap around)
    return any(1:2:length(bounds)) do i
        lo, hi = bounds[i], bounds[i+1]
        lo <= hi ? lo <= 5 < hi : (5 >= lo || 5 < hi)
    end
end

# Replace the atomic memory operation `inst` by a call to a function that checks whether
# its pointer points to local memory, and then performs it with plain accesses, or atomically
# otherwise. The function is meant to be inlined (it is `alwaysinline`).
function guard_local_atomic!(@nospecialize(inst::LLVM.Instruction))
    mod = LLVM.parent(LLVM.parent(LLVM.parent(inst)))
    args = collect(inst.operands)
    T = inst.value_type
    ft = LLVM.FunctionType(T, LLVMType[arg.value_type for arg in args])
    f = LLVM.Function(mod, "gpucompiler.local_atomic", ft)
    f.linkage = LLVM.Linkage.Internal
    push!(f.function_attributes, EnumAttribute(:alwaysinline))

    # the operation, on the arguments of the function. the clones would refer to the debug
    # info of the caller, so they get the location of the call when inlined instead.
    local_atomic, other_atomic = copy(inst), copy(inst)
    for clone in (local_atomic, other_atomic)
        clone.debug_location = nothing
        for (i, param) in enumerate(f.parameters)
            clone.operands[i] = param
        end
    end
    other_atomic.metadata["noalias.addrspace"] =
        MDNode(Metadata[ConstantInt(Int32(5)), ConstantInt(Int32(6))])

    isspacep = LLVM.Function(mod, LLVM.Intrinsic("llvm.nvvm.isspacep.local"))
    isspacep_ft = isspacep.function_type
    @dispose builder=IRBuilder() begin
        entry = BasicBlock(f, "entry")
        local_block = BasicBlock(f, "local")
        other_block = BasicBlock(f, "other")
        exit = BasicBlock(f, "exit")

        position!(builder, LLVM.at_end(entry))
        # (the intrinsic takes an `i8*` with typed pointers)
        ptr = f.parameters[inst isa LLVM.StoreInst ? 2 : 1]
        T_ptr = only(isspacep_ft.parameters)
        ptr = ptr.value_type == T_ptr ? ptr : bitcast!(builder, ptr, T_ptr)
        is_local = call!(builder, isspacep_ft, isspacep, [ptr])
        br!(builder, is_local, local_block, other_block)

        for (block, atomic) in ((local_block, local_atomic), (other_block, other_atomic))
            move!(atomic, LLVM.at_end(block))
            position!(builder, LLVM.at_end(block))
            br!(builder, exit)
        end

        position!(builder, LLVM.at_end(exit))
        if T isa LLVM.VoidType
            ret!(builder)
        else
            result = phi!(builder, T)
            append!(result.incoming, Tuple{LLVM.Value,BasicBlock}[(local_atomic, local_block),
                                                                  (other_atomic, other_block)])
            ret!(builder, result)
        end
    end
    # (after building the users of its result, which lowering replaces)
    demote_private_atomic!(local_atomic)

    @dispose builder=IRBuilder() begin
        position!(builder, LLVM.before(inst))
        call = call!(builder, ft, f, args)
        call.debug_location = inst.debug_location
        T isa LLVM.VoidType || replace_uses!(inst, call)
    end
    erase!(inst)
    return
end

function lower_local_atomics!(mod::LLVM.Module)
    changed = false
    @tracepoint "lower local atomics" begin

    atomics = LLVM.Instruction[inst for f in mod.functions for bb in f.blocks
                               for inst in bb.instructions if is_atomic_memop(inst)]
    guarded = false
    for inst in atomics
        if ptx_thread_private(inst.pointer_operand)
            demote_private_atomic!(inst)
            changed = true
        elseif (inst isa LLVM.LoadInst || inst isa LLVM.StoreInst) &&
               inst.ordering == LLVM.AtomicOrdering.Unordered
            continue
        elseif ptx_may_be_local(inst.pointer_operand) && !excludes_local(inst)
            guard_local_atomic!(inst)
            changed = guarded = true
        end
    end

    # inline the checks (the pass removes the functions)
    if guarded
        @dispose pb=PassBuilder() begin
            add!(pb, AlwaysInlinerPass())
            run!(pb, mod)
        end
    end

    end
    return changed
end


## LLVM passes

# Replace occurrences of __nvvm_reflect("foo") and llvm.nvvm.reflect with an integer.
#
# This matches LLVM's NVVMReflectPass: `__CUDA_ARCH` is derived from the target
# capability, `__CUDA_FTZ` is read from the `nvvm-reflect-ftz` module flag, and every
# other key folds to 0. Knobs like denormal flushing or FMAD contraction must be
# configured through module flags or LLVM fast-math flags, not here.
const NVVM_REFLECT_FUNCTION = "__nvvm_reflect"
function nvvm_reflect!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    changed = false
    @tracepoint "nvvmreflect" begin

    # pull __CUDA_FTZ from the nvvm-reflect-ftz module flag (same source LLVM uses)
    ftz_val = 0
    if haskey(mod.flags, "nvvm-reflect-ftz")
        flag = mod.flags["nvvm-reflect-ftz"]
        if flag isa LLVM.ConstantAsMetadata
            c = LLVM.Value(flag)
            if c isa ConstantInt
                ftz_val = Int(convert(Int64, c))
            end
        end
    end

    # the intrinsic is what clang's `__nvvm_reflect` builtin lowers to; it was overloaded
    # on the pointer type before LLVM 17 (e.g. `llvm.nvvm.reflect.p0i8`)
    reflect_functions = filter(collect(mod.functions)) do f
        fn = LLVM.name(f)
        fn == NVVM_REFLECT_FUNCTION || fn == "llvm.nvvm.reflect" ||
            startswith(fn, "llvm.nvvm.reflect.")
    end
    for reflect_function in reflect_functions
        isdeclaration(reflect_function) || error("_reflect function should not have a body")
        reflect_typ = reflect_function.function_type.return_type
        isa(reflect_typ, LLVM.IntegerType) || error("_reflect's return type should be integer")

        to_remove = []
        for use in reflect_function.uses
            call = use.user
            isa(call, LLVM.CallInst) || continue
            if length(call.operands) != 2
                @error """Unrecognized format of __nvvm_reflect call:
                          $(string(call))
                          Wrong number of operands: expected 2, got $(length(call.operands))."""
                continue
            end

            # decode the string argument
            if LLVM.version() >= v"17"
                # e.g. clang puts the string in the constant address space
                sym = strip_pointer_casts(call.operands[1])
            else
                str = call.operands[1]
                if !isa(str, LLVM.ConstantExpr) || str.opcode != LLVM.Opcode.GetElementPtr
                    @safe_error """Unrecognized format of __nvvm_reflect call:
                                   $(string(call))
                                   Operand should be a GEP instruction, got a $(typeof(str)). Please file an issue."""
                    continue
                end
                sym = str.operands[1]
                if isa(sym, LLVM.ConstantExpr) && sym.opcode == LLVM.Opcode.GetElementPtr
                    # CUDA 11.0 or below
                    sym = sym.operands[1]
                end
            end
            if !isa(sym, LLVM.GlobalVariable)
                @safe_error """Unrecognized format of __nvvm_reflect call:
                               $(string(call))
                               Operand should be a global variable, got a $(typeof(sym)). Please file an issue."""
                continue
            end
            sym_op = sym.initializer
            if sym_op === nothing || !isstring(sym_op)
                @safe_error """Unrecognized format of __nvvm_reflect call:
                               $(string(call))
                               Operand should be a constant string, got a $(typeof(sym_op)). Please file an issue."""
                continue
            end
            reflect_arg = chop(String(sym_op))  # without the terminating NUL

            # match LLVM's NVVMReflectPass: unknown keys fold to 0.
            reflect_val = if reflect_arg == "__CUDA_ARCH"
                ConstantInt(reflect_typ,
                            job.config.target.cap.major*100 + job.config.target.cap.minor*10)
            elseif reflect_arg == "__CUDA_FTZ"
                ConstantInt(reflect_typ, ftz_val)
            else
                ConstantInt(reflect_typ, 0)
            end

            replace_uses!(call, reflect_val)
            push!(to_remove, call)
            changed = true
        end

        # remove the calls to the function
        for val in to_remove
            @assert isempty(val.uses)
            erase!(val)
        end

        # maybe also delete the function
        if isempty(reflect_function.uses)
            erase!(reflect_function)
        end
    end

    end
    return changed
end

# The passes below rewrite `afn`-flagged f64 operations to NVPTX' fast lowerings.
# `apply_fastmath!` propagates job-wide `target.fastmath=true` as per-instruction
# `afn`, so a single flag check covers both per-call `@fastmath` and the job toggle.
# We emit NVPTX intrinsics by name (rather than libdevice `__nv_*`) so this doesn't
# depend on which libdevice symbols got linked in.
#
# Only f64 needs this: the back-end natively honors `afn` for f32 fdiv/sqrt/rsqrt
# (selecting the FTZ variants based on the `denormal-fp-math-f32` attribute), but
# lacks fast f64 lowerings. There is no hardware fast f64 div/sqrt, and the f64
# `rsqrt.approx.d` instruction is not selected for `1/sqrt(x)` upstream (NVPTX'
# `getSqrtEstimate` does not consult per-instruction `afn`, only the
# "reciprocal-estimates" function attribute).
#
# `PTXRSqrtFastPass` must run first: the rsqrt pattern (`fdiv afn 1.0, sqrt afn x`)
# spans an fdiv and a sqrt, so it has to claim both operands before the per-op
# passes below eat them.

# Rewrite `fdiv afn 1.0, sqrt afn(x)` on f64 to `nvvm.rsqrt.approx.d(x)`.
function ptx_rsqrt_fast!(mod::LLVM.Module)
    changed = false
    @tracepoint "ptx-rsqrt-fast" begin

    f64 = LLVM.DoubleType()

    # collect first to avoid mutation-during-iteration
    to_replace = Tuple{LLVM.FDivInst, LLVM.CallInst}[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FDivInst || continue
        inst.value_type == f64 || continue
        inst.fast_math.afn || continue

        # numerator must be the constant 1.0
        lhs = inst.operands[1]
        lhs isa LLVM.ConstantFP || continue
        convert(Float64, lhs) == 1.0 || continue

        # denominator must be an `afn`-flagged `llvm.sqrt.f64` call
        rhs = inst.operands[2]
        rhs isa LLVM.CallInst || continue
        callee = rhs.called_operand
        callee isa LLVM.Function || continue
        callee.name == "llvm.sqrt.f64" || continue
        rhs.fast_math.afn || continue

        push!(to_replace, (inst, rhs))
    end
    isempty(to_replace) && return false

    # declare intrinsics by name so LLVM keeps the exact non-overloaded names;
    # LLVM.Intrinsic + type params would mangle to *.f64, unrecognized by NVPTX.
    f64_ft = LLVM.FunctionType(f64, [f64])
    rsqrt_f64 = _declare_pure_intrinsic!(mod, "llvm.nvvm.rsqrt.approx.d", f64_ft)

    @dispose builder=IRBuilder() begin
        for (fdiv, sqrt_call) in to_replace
            x = sqrt_call.operands[1]
            position!(builder, LLVM.before(fdiv))

            replacement = call!(builder, f64_ft, rsqrt_f64, [x])

            replace_uses!(fdiv, replacement)
            erase!(fdiv)
            # sqrt may still be used elsewhere; only clean it up if dead now.
            if isempty(sqrt_call.uses)
                erase!(sqrt_call)
            end
            changed = true
        end
    end

    end # @tracepoint
    return changed
end
PTXRSqrtFastPass() = ModulePass("ptx-rsqrt-fast", ptx_rsqrt_fast!)

# Rewrite `afn`-flagged f64 `fdiv` to `rcp.approx.ftz.d` + one Newton step
# (there is no native fast f64 fdiv).
function ptx_fdiv_fast!(mod::LLVM.Module)
    changed = false
    @tracepoint "ptx-fdiv-fast" begin

    f64 = LLVM.DoubleType()

    # collect first to avoid mutation-during-iteration
    to_replace = LLVM.FDivInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FDivInst || continue
        inst.value_type == f64 || continue
        inst.fast_math.afn || continue
        push!(to_replace, inst)
    end
    isempty(to_replace) && return false

    f64_ft1 = LLVM.FunctionType(f64, [f64])
    rcp_f64 = _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.d", f64_ft1)
    fma_ft  = LLVM.FunctionType(f64, [f64, f64, f64])
    fma_f64 = _declare_pure_intrinsic!(mod, "llvm.fma.f64", fma_ft)
    one_f64 = ConstantFP(f64, 1.0)

    @dispose builder=IRBuilder() begin
        for inst in to_replace
            lhs, rhs = inst.operands[1], inst.operands[2]
            position!(builder, LLVM.before(inst))

            inv_y   = call!(builder, f64_ft1, rcp_f64, [rhs])
            neg_rhs = fneg!(builder, rhs)
            # Newton refinement, matching CUDA.jl's `FastMath.inv_fast(::Float64)`
            e       = call!(builder, fma_ft, fma_f64, [inv_y, neg_rhs, one_f64])
            e       = call!(builder, fma_ft, fma_f64, [e, e, e])
            inv_ref = call!(builder, fma_ft, fma_f64, [e, inv_y, inv_y])
            replacement = fmul!(builder, lhs, inv_ref)

            replace_uses!(inst, replacement)
            erase!(inst)
            changed = true
        end
    end

    end # @tracepoint
    return changed
end
PTXFDivFastPass() = ModulePass("ptx-fdiv-fast", ptx_fdiv_fast!)

# Rewrite `afn`-flagged `llvm.sqrt.f64` to `rcp.approx.ftz.d(rsqrt.approx.d(x))`
# (there is no native fast f64 sqrt; this matches NVPTX' `getSqrtEstimate`).
function ptx_fsqrt_fast!(mod::LLVM.Module)
    changed = false
    @tracepoint "ptx-fsqrt-fast" begin

    f64 = LLVM.DoubleType()

    to_replace = LLVM.CallInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        callee = inst.called_operand
        callee isa LLVM.Function || continue
        callee.name == "llvm.sqrt.f64" || continue
        inst.fast_math.afn || continue
        push!(to_replace, inst)
    end
    isempty(to_replace) && return false

    f64_ft = LLVM.FunctionType(f64, [f64])
    rcp_f64   = _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.d", f64_ft)
    rsqrt_f64 = _declare_pure_intrinsic!(mod, "llvm.nvvm.rsqrt.approx.d",   f64_ft)

    @dispose builder=IRBuilder() begin
        for inst in to_replace
            x = inst.operands[1]
            position!(builder, LLVM.before(inst))

            rsqrt = call!(builder, f64_ft, rsqrt_f64, [x])
            replacement = call!(builder, f64_ft, rcp_f64, [rsqrt])

            replace_uses!(inst, replacement)
            erase!(inst)
            changed = true
        end
    end

    end # @tracepoint
    return changed
end
PTXFSqrtFastPass() = ModulePass("ptx-fsqrt-fast", ptx_fsqrt_fast!)

# libNVVM ignores the `afn` flag, only approximating f32 division and square roots when
# asked to for the entire module (`-prec-div=0`, `-prec-sqrt=0`, and then with the slower
# `div.full`), so select the approximate instructions as NVPTX does. With `reciprocal_in_ptx`, also
# for NVPTX, which has no intrinsic for `rcp.approx.f32`.
function lower_approx_math!(mod::LLVM.Module; reciprocal_in_ptx::Bool=false)
    f32 = LLVM.FloatType()
    is_f32(T) = T == f32 || (T isa LLVM.VectorType && T.element_type == f32)
    function is_approx_sqrt(inst)
        inst isa LLVM.CallInst || return false
        callee = inst.called_operand
        callee isa LLVM.Function && startswith(callee.name, "llvm.sqrt.") &&
            is_f32(inst.value_type) && inst.fast_math.afn
    end
    divisions = LLVM.Instruction[]
    square_roots = LLVM.Instruction[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        if inst isa LLVM.FDivInst
            is_f32(inst.value_type) && inst.fast_math.afn && push!(divisions, inst)
        elseif is_approx_sqrt(inst)
            push!(square_roots, inst)
        end
    end
    isempty(divisions) && isempty(square_roots) && return false

    declare(name, ft) = _declare_pure_intrinsic!(mod, name, ft)
    unary = LLVM.FunctionType(f32, [f32])
    binary = LLVM.FunctionType(f32, [f32, f32])
    @dispose builder=IRBuilder() begin
        # replace `inst` by applying the scalar intrinsics to each of its lanes, where
        # `lane(v)` gives the current lane of a value of the same type
        function replace_lanes!(f, inst)
            suffix = flushes_f32_denormals(LLVM.parent(LLVM.parent(inst))) ? ".ftz.f" : ".f"
            intrinsic(name, ft) = name == "rcp" && reciprocal_in_ptx && suffix == ".f" ?
                LLVM.InlineAsm(ft, "rcp.approx.f32 \$0, \$1;", "=f,f", false) :
                declare("llvm.nvvm.$name.approx$suffix", ft)
            position!(builder, LLVM.before(inst))
            T = inst.value_type
            replacement = if T isa LLVM.VectorType
                vec = LLVM.UndefValue(T)
                for i in 0:T.length-1
                    idx = ConstantInt(Int32(i))
                    lane = f(intrinsic, v -> extract_element!(builder, v, idx))
                    vec = insert_element!(builder, vec, lane, idx)
                end
                vec
            else
                f(intrinsic, identity)
            end
            replace_uses!(inst, replacement)
            erase!(inst)
        end

        # divisions first, so that a reciprocal can use the operand of the square root it
        # divides by, as NVPTX selects a single `rsqrt` for that
        for inst in divisions
            lhs, rhs = inst.operands
            replace_lanes!(inst) do intrinsic, lane
                numerator = lane(lhs)
                if numerator isa LLVM.ConstantFP && convert(Float32, numerator) == 1f0
                    if is_approx_sqrt(rhs)
                        call!(builder, unary, intrinsic("rsqrt", unary),
                              [lane(rhs.operands[1])])
                    else
                        rcp = call!(builder, unary, intrinsic("rcp", unary), [lane(rhs)])
                        reciprocal_in_ptx ? _mark_call_readnone!(rcp) : rcp
                    end
                else
                    call!(builder, binary, intrinsic("div", binary), [numerator, lane(rhs)])
                end
            end
        end

        for inst in square_roots
            # only used by reciprocals, which became an `rsqrt`
            if isempty(inst.uses)
                erase!(inst)
                continue
            end
            x = inst.operands[1]
            replace_lanes!(inst) do intrinsic, lane
                call!(builder, unary, intrinsic("sqrt", unary), [lane(x)])
            end
        end
    end
    return true
end

# does a function flush f32 denormals, per its denormal mode attributes?
function flushes_f32_denormals(f::LLVM.Function)
    attrs = f.function_attributes
    for kind in ("denormal-fp-math-f32", "denormal-fp-math")
        attr = get(attrs, kind, nothing)
        attr === nothing && continue
        output = first(split(LLVM.value(attr), ','))
        return output in ("preserve-sign", "positive-zero")
    end
    return false
end
