# Generic `SparseWarpDispatch` LLVM IR Pass:
# Injects a warp-uniform bitmask/bytemask early-exit prologue at the VERY ENTRY of a
# compiled GPU kernel (100% CUDA-Graph compatible, 0 DtoH syncs, static grid dims).

module SparseWarpDispatch

using LLVM

export find_kernel_function, inject_sparse_warp_prologue!

function find_kernel_function(mod::LLVM.Module)
    if haskey(LLVM.metadata(mod), "nvvm.annotations")
        md = LLVM.metadata(mod)["nvvm.annotations"]
        for op in LLVM.operands(md)
            if op isa LLVM.MDNode && length(LLVM.operands(op)) >= 2
                fn_md = LLVM.operands(op)[1]
                tag_md = LLVM.operands(op)[2]
                if tag_md isa LLVM.MDString && String(tag_md) == "kernel"
                    val = LLVM.Value(fn_md)
                    if val isa LLVM.Function && !isempty(LLVM.blocks(val))
                        return val
                    end
                end
            end
        end
    end
    # Pass 1: strict PTX kernel calling convention (`ptx_kernel` == 71)
    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        LLVM.callconv(fn) == 71 && return fn
    end
    # Pass 2: mangled `_Z...gpu` kernel name fallback
    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        startswith(LLVM.name(fn), "_Z") && return fn
    end
    # Pass 3: largest julia_ function fallback
    best_fn = nothing; best_bbs = -1
    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        if startswith(LLVM.name(fn), "julia_") && !occursin("throw", LLVM.name(fn))
            n = length(LLVM.blocks(fn))
            if n > best_bbs
                best_bbs = n; best_fn = fn
            end
        end
    end
    return best_fn
end

function _ensure_sreg(mod::LLVM.Module, name::String)
    i32 = LLVM.Int32Type()
    haskey(LLVM.functions(mod), name) && return LLVM.functions(mod)[name]
    f = LLVM.Function(mod, name, LLVM.FunctionType(i32, LLVM.LLVMType[]))
    return f
end

function _get_nvvm_maxntid(mod::LLVM.Module, fn::LLVM.Function)
    # Modern LLVM (>= 16) encodes maxntid as a comma-separated function string attribute `"nvvm.maxntid"`
    attr = get(LLVM.function_attributes(fn), "nvvm.maxntid", nothing)
    if attr !== nothing
        parts = split(LLVM.value(attr), ',')
        vals = [tryparse(Int, strip(p)) for p in parts]
        if !isempty(vals) && all(!isnothing, vals)
            return prod(Int(v) for v in vals)
        end
    end
    # Legacy LLVM / nvvm.annotations metadata: collect maxntidx * maxntidy * maxntidz (defaulting absent dims to 1)
    if haskey(LLVM.metadata(mod), "nvvm.annotations")
        md = LLVM.metadata(mod)["nvvm.annotations"]
        dims = Dict("maxntidx" => 1, "maxntidy" => 1, "maxntidz" => 1)
        found = false
        for op in LLVM.operands(md)
            op isa LLVM.MDNode || continue
            ops = LLVM.operands(op)
            length(ops) >= 3 || continue
            fn_val = try LLVM.Value(ops[1]) catch; nothing end
            fn_val == fn || continue
            for j in 2:2:(length(ops) - 1)
                tag = ops[j]
                tag isa LLVM.MDString || continue
                name = String(tag)
                if haskey(dims, name)
                    v = try LLVM.Value(ops[j + 1]) catch; nothing end
                    if v isa LLVM.ConstantInt
                        dims[name] = Int(convert(Int64, v))
                        found = true
                    end
                end
            end
        end
        found && return dims["maxntidx"] * dims["maxntidy"] * dims["maxntidz"]
    end
    return nothing
end

# ------------------------------------------------------------------------------
# `inject_sparse_warp_prologue!`
# ------------------------------------------------------------------------------
# Rewrites kernel `K(args...)` -> `K(args..., ptr addrspace(1) readonly noalias %__sparse_warp_mask)`
# and prepends the warp-uniform early-exit prologue BEFORE any 3D field load or parameter unpack.
#
# Modes:
#   - `:bitmask_1bit`   : 1 bit / 32-thread warp (`400 KiB` at `1024^2 x 100`, L2-resident)
#   - `:bytemask_1byte` : 1 byte / 32-thread warp (`3.125 MiB` at `1024^2 x 100`, zero-atomic write)
#   - `:column_1bit`    : 1 bit / (i, j) column (`128 KiB` at `1024^2`)
function inject_sparse_warp_prologue!(mod::LLVM.Module;
                                      block_size::Int=256,
                                      mode::Symbol=:bitmask_1bit,
                                      mark_invariant::Bool=true,
                                      emit_ldg_nc::Bool=true)
    old_fn = find_kernel_function(mod)
    old_fn === nothing && error("No kernel function found in module")

    detected_ntid = _get_nvvm_maxntid(mod, old_fn)
    eff_bs = detected_ntid !== nothing ? detected_ntid : block_size
    warps_per_block = eff_bs ÷ 32
    @assert eff_bs % 32 == 0 "block_size ($eff_bs) must be a multiple of 32"

    i8  = LLVM.Int8Type()
    i32 = LLVM.Int32Type()
    i64 = LLVM.Int64Type()
    elem_ty = mode === :bytemask_1byte ? i8 : i32
    ptr_g = LLVM.PointerType(elem_ty, 1)

    old_ft = LLVM.function_type(old_fn)
    old_params = collect(LLVM.parameters(old_ft))
    new_params = vcat(old_params, [ptr_g])
    new_ft = LLVM.FunctionType(LLVM.return_type(old_ft), new_params)

    old_name = LLVM.name(old_fn)
    LLVM.name!(old_fn, old_name * "__pre_sparse")
    new_fn = LLVM.Function(mod, old_name, new_ft)
    LLVM.callconv!(new_fn, LLVM.callconv(old_fn))
    LLVM.linkage!(new_fn, LLVM.linkage(old_fn))

    for attr in collect(LLVM.function_attributes(old_fn))
        push!(LLVM.function_attributes(new_fn), attr)
    end
    old_args = collect(LLVM.parameters(old_fn))
    new_args = collect(LLVM.parameters(new_fn))
    old_pattrs = LLVM.parameter_attributes(old_fn)
    new_pattrs = LLVM.parameter_attributes(new_fn)
    for i in 1:length(old_args)
        LLVM.name!(new_args[i], LLVM.name(old_args[i]))
        for attr in collect(old_pattrs[i])
            push!(new_pattrs[i], attr)
        end
        LLVM.replace_uses!(old_args[i], new_args[i])
    end
    mask_arg = new_args[end]
    LLVM.name!(mask_arg, "__sparse_warp_mask")
    push!(new_pattrs[length(new_args)], LLVM.EnumAttribute("readonly"))
    push!(new_pattrs[length(new_args)], LLVM.EnumAttribute("noalias"))

    sparse_entry = LLVM.BasicBlock(new_fn, "sparse_warp_entry")
    sparse_exit  = LLVM.BasicBlock(new_fn, "sparse_warp_exit")

    old_bbs = collect(LLVM.blocks(old_fn))
    orig_entry = old_bbs[1]
    orig_allocas = [ins for ins in LLVM.instructions(orig_entry)
                    if ins isa LLVM.AllocaInst &&
                       all(op -> !(op isa LLVM.Instruction) || LLVM.parent(op) != orig_entry,
                           LLVM.operands(ins))]
    anchor_bb = sparse_exit
    for bb in old_bbs
        LLVM.move!(bb, LLVM.after(anchor_bb))
        anchor_bb = bb
    end

    LLVM.replace_uses!(old_fn, new_fn)
    LLVM.erase!(old_fn)

    # Only emit legacy "kernel" nvvm.annotation when not already marked with ptx_kernel callconv
    if LLVM.callconv(new_fn) != 71
        nvvm_md = get!(mod.metadata, "nvvm.annotations")
        has_k_md = false
        for op in LLVM.operands(nvvm_md)
            if op isa LLVM.MDNode && length(LLVM.operands(op)) >= 2
                v = try LLVM.Value(LLVM.operands(op)[1]) catch; nothing end
                if v == new_fn && LLVM.operands(op)[2] isa LLVM.MDString && String(LLVM.operands(op)[2]) == "kernel"
                    has_k_md = true
                end
            end
        end
        if !has_k_md
            push!(LLVM.operands(nvvm_md),
                  LLVM.MDNode([LLVM.Metadata(new_fn), LLVM.MDString("kernel"), LLVM.Metadata(LLVM.ConstantInt(i32, 1))]))
        end
    end

    LLVM.@dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(sparse_exit))
        LLVM.ret!(builder)
    end

    f_ctaid = _ensure_sreg(mod, "llvm.nvvm.read.ptx.sreg.ctaid.x")
    f_tid   = _ensure_sreg(mod, "llvm.nvvm.read.ptx.sreg.tid.x")
    ft_sreg = LLVM.function_type(f_ctaid)

    LLVM.@dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(sparse_entry))
        bid = LLVM.call!(builder, ft_sreg, f_ctaid, LLVM.Value[], "sp.bid")
        tid = LLVM.call!(builder, ft_sreg, f_tid, LLVM.Value[], "sp.tid")

        w_in_blk = LLVM.lshr!(builder, tid, LLVM.ConstantInt(i32, 5), "sp.winblk")
        if ispow2(warps_per_block)
            sh = trailing_zeros(warps_per_block)
            base_w = LLVM.shl!(builder, bid, LLVM.ConstantInt(i32, sh), "sp.basew")
            wid = LLVM.or!(builder, base_w, w_in_blk, "sp.wid")
        else
            base_w = LLVM.mul!(builder, bid, LLVM.ConstantInt(i32, warps_per_block), "sp.basew")
            wid = LLVM.add!(builder, base_w, w_in_blk, "sp.wid")
        end

        if mode === :bitmask_1bit || mode === :column_1bit
            word_idx = LLVM.lshr!(builder, wid, LLVM.ConstantInt(i32, 5), "sp.widx")
            bit_idx  = LLVM.and!(builder, wid, LLVM.ConstantInt(i32, 31), "sp.bidx")
            word_idx64 = LLVM.zext!(builder, word_idx, i64, "sp.widx64")
            gep = LLVM.inbounds_gep!(builder, i32, mask_arg, [word_idx64], "sp.ptr")
            word = if emit_ldg_nc
                ft_ld = LLVM.FunctionType(i32, [ptr_g])
                asm_ld = LLVM.InlineAsm(ft_ld, "ld.global.nc.u32 \$0, [\$1];", "=r,l", false)
                c = LLVM.call!(builder, ft_ld, asm_ld, [gep], "sp.word")
                push!(LLVM.function_attributes(c), LLVM.EnumAttribute("nounwind"))
                if LLVM.version() >= v"16"
                    push!(LLVM.function_attributes(c),
                          LLVM.EnumAttribute("memory", LLVM.MemoryEffects(:read).data))
                else
                    push!(LLVM.function_attributes(c), LLVM.EnumAttribute("readonly"))
                end
                c
            else
                ld = LLVM.load!(builder, i32, gep, "sp.word")
                LLVM.alignment!(ld, 4)
                if mark_invariant
                    LLVM.metadata(ld)["invariant.load"] = LLVM.MDNode(LLVM.Metadata[])
                end
                ld
            end
            shifted = LLVM.lshr!(builder, word, bit_idx, "sp.sh")
            bit1 = LLVM.and!(builder, shifted, LLVM.ConstantInt(i32, 1), "sp.bit")
            is_active = LLVM.icmp!(builder, LLVM.API.LLVMIntNE, bit1, LLVM.ConstantInt(i32, 0), "sp.act")
            LLVM.br!(builder, is_active, orig_entry, sparse_exit)
        elseif mode === :bytemask_1byte
            wid64 = LLVM.zext!(builder, wid, i64, "sp.wid64")
            gep = LLVM.inbounds_gep!(builder, i8, mask_arg, [wid64], "sp.bptr")
            ld = LLVM.load!(builder, i8, gep, "sp.byte")
            LLVM.alignment!(ld, 1)
            if mark_invariant
                LLVM.metadata(ld)["invariant.load"] = LLVM.MDNode(LLVM.Metadata[])
            end
            is_active = LLVM.icmp!(builder, LLVM.API.LLVMIntNE, ld, LLVM.ConstantInt(i8, 0), "sp.act")
            LLVM.br!(builder, is_active, orig_entry, sparse_exit)
        else
            error("Unknown SparseWarpDispatch mode: $mode")
        end
    end

    # Hoist all static AllocaInsts from orig_entry to the top of the new entry block `sparse_entry`
    # so they remain valid static entry-block stack allocations for LLVM/NVPTX.
    if !isempty(orig_allocas)
        first_sp = first(LLVM.instructions(sparse_entry))
        for a in orig_allocas
            LLVM.move!(a, LLVM.before(first_sp))
        end
    end

    return (fn_name=old_name, block_size=eff_bs, warps_per_block=warps_per_block, mode=mode)
end

end # module SparseWarpDispatch
