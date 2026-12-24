# Transcendental Diet & Cold-Region Outliner LLVM IR Passes:
#
#   Pass A (`ColdRegionOutlinerPass`):
#     A1. Post-Early-Exit Cold Body Outliner with GEP/BitCast/Cast Live-In Sinking:
#         Detects kernels with domain early exits guarding a large single-entry void-returning
#         body, sinks address-derivation chains (`GEP`/`BitCast`/`SExt`/`ZExt`/`Trunc`) into
#         the outlined `noinline cold` internal device function so redundant pointer GEPs
#         collapse to their base pointers, eliminating hot-path spills before early exits.
#     A2. Inner SESE Cold Region Outliner:
#         Extracts guarded conditional SESE sub-regions with narrow live-in/live-out scalar
#         sets into `noinline cold` internal device functions using by-value struct returns.
#
#   Pass B (`TranscendentalDietPass` + `ConstantPowPass` + `RcpConstFoldPass` + `ReciprocalCSE`):
#     Separates numerical precision tiers:
#       - `:exact_0ulp`        (0 ULP): constant `rcp.approx.ftz(1.0)` fold + exact constant-exponent
#                                       `__nv_powf(x, {0,1,2,3,-1,0.5,-0.5,1/3})` rewrites.
#       - `:divfull_2ulp`      (<=2 ULP): `:exact_0ulp` + `fdiv f32 -> llvm.nvvm.div.full` (NO `.ftz`).
#       - `:recip_cse_2ulp`    (<=2 ULP): `:divfull_2ulp` + same-BB shared-denominator RecipCSE +
#                                         `sqrt.approx.ftz` / `rsqrt.approx.ftz`.
#       - `:fast_trans`        (FastMath): rewrites `__nv_powf/expf/exp10f/logf/log10f/cbrtf`
#                                          to PTX `ex2`/`lg2` + `div.approx` + `RecipCSE`.
#       - `:sfu_diet`          (SFU-minimal): `__nv_exp* -> ex2`, keeps 0-MUFU poly `__nv_log*`,
#                                             1-MUFU Chebyshev+Halley `__nv_cbrtf` (with 2^24 subnormal
#                                             prescaling guard when `ftz == false`!), `__nv_powf -> ex2/lg2`.
#       - `:sfu_diet_keep_pow` (`C4_sfuDiet_5ulp`, <=5-6 ULP): same as `:sfu_diet` while keeping
#                                                              IEEE `__nv_powf`.

# Chebyshev minimax quadratic on [1, 2] for cbrt(m): max rel err ~ 1.4e-3 (~9.5 bits);
# 1 Halley step triples accuracy to ~28.5 bits (> 24-bit Float32 mantissa) using ONLY 1 MUFU.RCP.
const _CBRT_C0 = 0.62568724f0
const _CBRT_C1 = 0.43356058f0
const _CBRT_C2 = -0.05836172f0
const _CBRT2_1 = Float32(2.0^(1 / 3))
const _CBRT2_2 = Float32(2.0^(2 / 3))

# ==============================================================================
# PASS B1 (Strict 0-ULP): ConstantPowExactPass + RcpConstFoldPass
# ==============================================================================
function rcp_const_and_exact_pow!(mod::LLVM.Module; powf::String="__nv_powf")
    f32 = LLVM.FloatType()
    ft1 = LLVM.FunctionType(f32, [f32])

    n_rcp_folded = 0
    n_pow_rewritten = 0
    to_erase = LLVM.Instruction[]

    @dispose builder=LLVM.IRBuilder() begin
        for f in LLVM.functions(mod)
            LLVM.isdeclaration(f) && continue
            for bb in LLVM.blocks(f), inst in collect(LLVM.instructions(bb))
                inst isa LLVM.CallInst || continue
                op = LLVM.called_operand(inst)
                if op isa LLVM.InlineAsm && occursin("rcp.approx.ftz.f32", string(op))
                    arg = LLVM.operands(inst)[1]
                    if arg isa LLVM.ConstantFP
                        v = convert(Float32, arg)
                        if v == 1.0f0 || v == -1.0f0 || v == 2.0f0 || v == 0.5f0 || v == 4.0f0 || v == 0.25f0
                            LLVM.replace_uses!(inst, LLVM.ConstantFP(f32, 1.0f0 / v))
                            push!(to_erase, inst)
                            n_rcp_folded += 1
                        end
                    end
                elseif op isa LLVM.Function && LLVM.name(op) == powf
                    x, y = LLVM.operands(inst)[1], LLVM.operands(inst)[2]
                    y isa LLVM.ConstantFP || continue
                    c = convert(Float32, y)
                    LLVM.position!(builder, LLVM.before(inst))
                    rep = if c == 0.0f0
                        LLVM.ConstantFP(f32, 1.0f0)
                    elseif c == 1.0f0
                        x
                    elseif c == 2.0f0
                        LLVM.fmul!(builder, x, x)
                    elseif c == 3.0f0
                        x2 = LLVM.fmul!(builder, x, x)
                        LLVM.fmul!(builder, x2, x)
                    elseif c == -1.0f0
                        LLVM.fdiv!(builder, LLVM.ConstantFP(f32, 1.0f0), x)
                    elseif c == 0.5f0
                        sq = _declare_pure_intrinsic!(mod, "llvm.sqrt.f32", ft1)
                        LLVM.call!(builder, ft1, sq, [x])
                    elseif c == -0.5f0
                        sq = _declare_pure_intrinsic!(mod, "llvm.sqrt.f32", ft1)
                        s = LLVM.call!(builder, ft1, sq, [x])
                        LLVM.fdiv!(builder, LLVM.ConstantFP(f32, 1.0f0), s)
                    elseif c == Float32(1 / 3)
                        cb = _declare_pure_intrinsic!(mod, "__nv_cbrtf", ft1)
                        LLVM.call!(builder, ft1, cb, [x])
                    else
                        nothing
                    end
                    if rep !== nothing
                        LLVM.replace_uses!(inst, rep)
                        push!(to_erase, inst)
                        n_pow_rewritten += 1
                    end
                end
            end
        end
    end
    for inst in to_erase
        LLVM.erase!(inst)
    end
    return (; n_rcp_folded, n_pow_rewritten)
end

# ==============================================================================
# PASS B2/B3/B4: TranscendentalDietPass (pre-libdevice linking) + Division/Sqrt Diet
# ==============================================================================
function emit_1mufu_cbrt!(builder::LLVM.IRBuilder, x::LLVM.Value, f32, i32,
                          fabs_fn, csgn_fn, fma_fn, rcp_fn; ftz::Bool=false)
    ft1 = LLVM.FunctionType(f32, [f32])
    ft2 = LLVM.FunctionType(f32, [f32, f32])
    ft3 = LLVM.FunctionType(f32, [f32, f32, f32])

    ax_orig = LLVM.call!(builder, ft1, fabs_fn, [x])
    if !ftz
        # Subnormal prescaling guard (2^24 prescale / 2^-8 post-scale):
        # When `ftz == false`, subnormal 0 < |x| < 2^-126 has e_biased == 0, which would
        # wrap `e_s = e_biased - 1` to 0xFFFFFFFF (producing NaN). Prescaling by 2^24 maps
        # every Float32 subnormal [2^-149, 2^-126) into normal [2^-125, 2^-102), and
        # multiplying the result by exact cbrt(2^-24) = 2^-8 yields exact finite cbrt (0 NaN).
        is_sub = LLVM.fcmp!(builder, LLVM.API.LLVMRealOLT, ax_orig,
                            LLVM.ConstantFP(f32, floatmin(Float32)))
        ax_hi = LLVM.fmul!(builder, ax_orig, LLVM.ConstantFP(f32, ldexp(1.0f0, 24)))
        ax = LLVM.select!(builder, is_sub, ax_hi, ax_orig)
    else
        is_sub = nothing
        ax = ax_orig
    end

    bits = LLVM.bitcast!(builder, ax, i32)
    e_biased = LLVM.lshr!(builder, bits, LLVM.ConstantInt(i32, 23))
    e_s = LLVM.sub!(builder, e_biased, LLVM.ConstantInt(i32, 1))
    q = LLVM.udiv!(builder, e_s, LLVM.ConstantInt(i32, 3))
    q3 = LLVM.mul!(builder, q, LLVM.ConstantInt(i32, 3))
    r = LLVM.sub!(builder, e_s, q3)

    mant_bits = LLVM.and!(builder, bits, LLVM.ConstantInt(i32, Int32(0x007fffff)))
    m_bits = LLVM.or!(builder, mant_bits, LLVM.ConstantInt(i32, Int32(0x3f800000)))
    m = LLVM.bitcast!(builder, m_bits, f32)

    p1 = LLVM.call!(builder, ft3, fma_fn, [m, LLVM.ConstantFP(f32, _CBRT_C2), LLVM.ConstantFP(f32, _CBRT_C1)])
    p  = LLVM.call!(builder, ft3, fma_fn, [m, p1, LLVM.ConstantFP(f32, _CBRT_C0)])

    is_r1 = LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, r, LLVM.ConstantInt(i32, 1))
    is_r2 = LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, r, LLVM.ConstantInt(i32, 2))
    sr1 = LLVM.select!(builder, is_r1, LLVM.ConstantFP(f32, _CBRT2_1), LLVM.ConstantFP(f32, 1.0f0))
    scale_r = LLVM.select!(builder, is_r2, LLVM.ConstantFP(f32, _CBRT2_2), sr1)

    q85 = LLVM.add!(builder, q, LLVM.ConstantInt(i32, 85))
    exp_bits = LLVM.shl!(builder, q85, LLVM.ConstantInt(i32, 23))
    exp_f = LLVM.bitcast!(builder, exp_bits, f32)
    y0 = LLVM.fmul!(builder, LLVM.fmul!(builder, p, scale_r), exp_f)

    # 1 Halley step using ONLY 1 MUFU.RCP (0 EX2, 0 LG2)!
    y0_3 = LLVM.fmul!(builder, LLVM.fmul!(builder, y0, y0), y0)
    num = LLVM.call!(builder, ft3, fma_fn, [LLVM.ConstantFP(f32, 2.0f0), ax, y0_3])
    den = LLVM.call!(builder, ft3, fma_fn, [LLVM.ConstantFP(f32, 2.0f0), y0_3, ax])
    inv_d = LLVM.call!(builder, ft1, rcp_fn, [den])
    y1 = LLVM.fmul!(builder, y0, LLVM.fmul!(builder, num, inv_d))

    if !ftz
        scale_back = LLVM.select!(builder, is_sub,
                                  LLVM.ConstantFP(f32, ldexp(1.0f0, -8)),
                                  LLVM.ConstantFP(f32, 1.0f0))
        y1 = LLVM.fmul!(builder, y1, scale_back)
    end

    iszero = LLVM.fcmp!(builder, LLVM.API.LLVMRealOEQ, ax_orig, LLVM.ConstantFP(f32, 0.0f0))
    y1z = LLVM.select!(builder, iszero, LLVM.ConstantFP(f32, 0.0f0), y1)
    return LLVM.call!(builder, ft2, csgn_fn, [y1z, x])
end

function apply_transcendental_diet_pre_opt!(mod::LLVM.Module, tier::Symbol; ftz::Bool=false,
                                            functions=LLVM.functions(mod), only=Returns(true))
    tier === :none && return (n_trans=0, n_pow_exact=0)

    f32 = LLVM.FloatType()
    i32 = LLVM.Int32Type()
    ft1 = LLVM.FunctionType(f32, [f32])
    ft2 = LLVM.FunctionType(f32, [f32, f32])
    ft3 = LLVM.FunctionType(f32, [f32, f32, f32])

    ex2_fn   = _declare_pure_intrinsic!(mod, "llvm.nvvm.ex2.approx.ftz.f", ft1)
    lg2_fn   = _declare_pure_intrinsic!(mod, "llvm.nvvm.lg2.approx.ftz.f", ft1)
    rcp_fn   = _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.f", ft1)
    fabs_fn  = _declare_pure_intrinsic!(mod, "llvm.fabs.f32", ft1)
    csgn_fn  = _declare_pure_intrinsic!(mod, "llvm.copysign.f32", ft2)
    fma_fn   = _declare_pure_intrinsic!(mod, "llvm.fma.f32", ft3)

    n_trans = 0
    n_pow_exact = 0
    @dispose builder=LLVM.IRBuilder() begin
        for f in functions
            LLVM.isdeclaration(f) && continue
            # Never rewrite inside libdevice math implementations themselves!
            startswith(LLVM.name(f), "__nv_") && continue
            for bb in LLVM.blocks(f), inst in collect(LLVM.instructions(bb))
                inst isa LLVM.CallInst && only(inst) || continue
                op = LLVM.called_operand(inst)
                op isa LLVM.Function || continue
                nm = LLVM.name(op)
                LLVM.position!(builder, LLVM.before(inst))
                rep = nothing
                if nm == "__nv_powf"
                    x, y = LLVM.operands(inst)[1], LLVM.operands(inst)[2]
                    if y isa LLVM.ConstantFP
                        c = convert(Float32, y)
                        if c == 0.0f0; rep = LLVM.ConstantFP(f32, 1.0f0)
                        elseif c == 1.0f0; rep = x
                        elseif c == 2.0f0; rep = LLVM.fmul!(builder, x, x)
                        elseif c == 3.0f0; rep = LLVM.fmul!(builder, LLVM.fmul!(builder, x, x), x)
                        elseif c == -1.0f0; rep = LLVM.fdiv!(builder, LLVM.ConstantFP(f32, 1.0f0), x)
                        elseif c == 0.5f0; rep = LLVM.call!(builder, ft1, _declare_pure_intrinsic!(mod, "llvm.sqrt.f32", ft1), [x])
                        elseif c == -0.5f0
                            s = LLVM.call!(builder, ft1, _declare_pure_intrinsic!(mod, "llvm.sqrt.f32", ft1), [x])
                            rep = LLVM.fdiv!(builder, LLVM.ConstantFP(f32, 1.0f0), s)
                        elseif c == Float32(1 / 3)
                            rep = LLVM.call!(builder, ft1, _declare_pure_intrinsic!(mod, "__nv_cbrtf", ft1), [x])
                        end
                        rep !== nothing && (n_pow_exact += 1)
                    end
                    if rep === nothing && (tier === :fast_trans || tier === :sfu_diet)
                        rep = LLVM.call!(builder, ft1, ex2_fn, [LLVM.fmul!(builder, LLVM.call!(builder, ft1, lg2_fn, [x]), y)])
                        n_trans += 1
                    end
                elseif tier === :fast_trans || tier === :sfu_diet || tier === :sfu_diet_keep_pow
                    if nm == "__nv_expf"
                        x = LLVM.operands(inst)[1]
                        rep = LLVM.call!(builder, ft1, ex2_fn, [LLVM.fmul!(builder, x, LLVM.ConstantFP(f32, Float32(log2(ℯ))))])
                        n_trans += 1
                    elseif nm == "__nv_exp10f"
                        x = LLVM.operands(inst)[1]
                        rep = LLVM.call!(builder, ft1, ex2_fn, [LLVM.fmul!(builder, x, LLVM.ConstantFP(f32, Float32(log2(10.0))))])
                        n_trans += 1
                    elseif nm == "__nv_logf" && tier === :fast_trans
                        x = LLVM.operands(inst)[1]
                        rep = LLVM.fmul!(builder, LLVM.call!(builder, ft1, lg2_fn, [x]), LLVM.ConstantFP(f32, Float32(log(2.0))))
                        n_trans += 1
                    elseif nm == "__nv_log10f" && tier === :fast_trans
                        x = LLVM.operands(inst)[1]
                        rep = LLVM.fmul!(builder, LLVM.call!(builder, ft1, lg2_fn, [x]), LLVM.ConstantFP(f32, Float32(log10(2.0))))
                        n_trans += 1
                    elseif nm == "__nv_cbrtf"
                        x = LLVM.operands(inst)[1]
                        if tier === :fast_trans
                            ax = LLVM.call!(builder, ft1, fabs_fn, [x])
                            e = LLVM.call!(builder, ft1, ex2_fn, [LLVM.fmul!(builder, LLVM.call!(builder, ft1, lg2_fn, [ax]), LLVM.ConstantFP(f32, Float32(1 / 3)))])
                            rep = LLVM.call!(builder, ft2, csgn_fn, [e, x])
                        else
                            rep = emit_1mufu_cbrt!(builder, x, f32, i32, fabs_fn, csgn_fn, fma_fn, rcp_fn; ftz)
                        end
                        n_trans += 1
                    end
                end
                if rep !== nothing
                    LLVM.replace_uses!(inst, rep)
                    LLVM.erase!(inst)
                end
            end
        end
    end
    return (; n_trans, n_pow_exact)
end

function apply_transcendental_diet_post_opt!(mod::LLVM.Module, tier::Symbol; ftz::Bool=false,
                                             powf::String="__nv_powf")
    tier === :none && return (n_fdiv=0, n_sqrt=0, n_rcp_fold=0, n_pow_exact=0)

    exact_res = rcp_const_and_exact_pow!(mod; powf)
    tier === :exact_0ulp && return (n_fdiv=0, n_sqrt=0,
                                    n_rcp_fold=exact_res.n_rcp_folded,
                                    n_pow_exact=exact_res.n_pow_rewritten)

    f32 = LLVM.FloatType()
    ft1 = LLVM.FunctionType(f32, [f32])
    ft2 = LLVM.FunctionType(f32, [f32, f32])

    n_fdiv = 0; n_sqrt = 0
    @dispose builder=LLVM.IRBuilder() begin
        if tier === :divfull_2ulp
            # Preserve NO-.ftz `llvm.nvvm.div.full` so subnormal `safe_divide` never hits 0/0 = NaN.
            div_full = _declare_pure_intrinsic!(mod, "llvm.nvvm.div.full", ft2)
            for f in LLVM.functions(mod)
                LLVM.isdeclaration(f) && continue
                for bb in LLVM.blocks(f), inst in collect(LLVM.instructions(bb))
                    if inst isa LLVM.FDivInst && LLVM.value_type(inst) == f32
                        LLVM.position!(builder, LLVM.before(inst))
                        rep = LLVM.call!(builder, ft2, div_full, [LLVM.operands(inst)[1], LLVM.operands(inst)[2]])
                        LLVM.replace_uses!(inst, rep); LLVM.erase!(inst)
                        n_fdiv += 1
                    end
                end
            end
        elseif tier === :recip_cse_2ulp || tier === :fast_trans || tier === :sfu_diet || tier === :sfu_diet_keep_pow
            suf      = ftz ? ".ftz.f" : ".f"
            rcp_fn   = ftz ? _declare_pure_intrinsic!(mod, "llvm.nvvm.rcp.approx.ftz.f", ft1) : nothing
            div_intr = (tier === :recip_cse_2ulp || !ftz) ? "llvm.nvvm.div.full" : "llvm.nvvm.div.approx.ftz.f"
            div_fn   = _declare_pure_intrinsic!(mod, div_intr, ft2)
            sqrt_fn  = _declare_pure_intrinsic!(mod, "llvm.nvvm.sqrt.approx" * suf, ft1)
            rsqrt_fn = _declare_pure_intrinsic!(mod, "llvm.nvvm.rsqrt.approx" * suf, ft1)

            for f in LLVM.functions(mod)
                LLVM.isdeclaration(f) && continue
                for bb in LLVM.blocks(f)
                    den_cnt = Dict{LLVM.Value, Int}()
                    for inst in LLVM.instructions(bb)
                        if inst isa LLVM.FDivInst && LLVM.value_type(inst) == f32
                            d = LLVM.operands(inst)[2]
                            den_cnt[d] = get(den_cnt, d, 0) + 1
                        end
                    end
                    for inst in collect(LLVM.instructions(bb))
                        if inst isa LLVM.FDivInst && LLVM.value_type(inst) == f32
                            lhs, rhs = LLVM.operands(inst)[1], LLVM.operands(inst)[2]
                            LLVM.position!(builder, LLVM.before(inst))
                            if lhs isa LLVM.ConstantFP && convert(Float32, lhs) == 1.0f0 &&
                               rhs isa LLVM.CallInst && LLVM.called_operand(rhs) isa LLVM.Function &&
                               LLVM.name(LLVM.called_operand(rhs)) in ("llvm.sqrt.f32", "llvm.nvvm.sqrt.approx.f", "llvm.nvvm.sqrt.approx.ftz.f")
                                rep = LLVM.call!(builder, ft1, rsqrt_fn, [LLVM.operands(rhs)[1]])
                                LLVM.replace_uses!(inst, rep); LLVM.erase!(inst)
                                isempty(LLVM.uses(rhs)) && LLVM.erase!(rhs)
                                n_fdiv += 1; n_sqrt += 1; continue
                            elseif rcp_fn !== nothing && lhs isa LLVM.ConstantFP && convert(Float32, lhs) == 1.0f0
                                rep = LLVM.call!(builder, ft1, rcp_fn, [rhs])
                            elseif rcp_fn !== nothing && get(den_cnt, rhs, 0) >= 2
                                inv_d = LLVM.call!(builder, ft1, rcp_fn, [rhs])
                                rep = LLVM.fmul!(builder, lhs, inv_d)
                            else
                                rep = LLVM.call!(builder, ft2, div_fn, [lhs, rhs])
                            end
                            LLVM.replace_uses!(inst, rep); LLVM.erase!(inst)
                            n_fdiv += 1
                        elseif inst isa LLVM.CallInst && LLVM.called_operand(inst) isa LLVM.Function &&
                               LLVM.name(LLVM.called_operand(inst)) == "llvm.sqrt.f32"
                            LLVM.position!(builder, LLVM.before(inst))
                            rep = LLVM.call!(builder, ft1, sqrt_fn, [LLVM.operands(inst)[1]])
                            LLVM.replace_uses!(inst, rep); LLVM.erase!(inst)
                            n_sqrt += 1
                        end
                    end
                end
            end
        end
    end
    return (; n_fdiv, n_sqrt, n_rcp_fold=exact_res.n_rcp_folded, n_pow_exact=exact_res.n_pow_rewritten)
end

function apply_transcendental_diet!(mod::LLVM.Module, tier::Symbol; ftz::Bool=false)
    r1 = apply_transcendental_diet_pre_opt!(mod, tier; ftz)
    r2 = apply_transcendental_diet_post_opt!(mod, tier; ftz)
    return (; r1.n_trans, r2.n_fdiv, r2.n_sqrt, r2.n_rcp_fold, n_pow_exact=r1.n_pow_exact + r2.n_pow_exact)
end

# ==============================================================================
# PASS A: Automatic ColdRegionOutlinerPass (with Live-In GEP/Cast Rematerialization)
# ==============================================================================

function is_remat_addr_inst(v::LLVM.Value)
    return (v isa LLVM.GetElementPtrInst) ||
           (v isa LLVM.BitCastInst) ||
           (v isa LLVM.SExtInst) ||
           (v isa LLVM.ZExtInst) ||
           (v isa LLVM.TruncInst) ||
           (v isa LLVM.IntToPtrInst) ||
           (v isa LLVM.PtrToIntInst)
end

function sink_live_in_geps(raw_live_in::Vector{LLVM.Value}, vis_bbs::Set{LLVM.BasicBlock}, excluded_insts::Set{LLVM.Instruction})
    remat_set = Set{LLVM.Instruction}()
    remat_order = LLVM.Instruction[]
    compact_in = LLVM.Value[]
    compact_set = Set{LLVM.Value}()
    visited = Set{LLVM.Value}()

    function visit(v::LLVM.Value)
        v in visited && return
        push!(visited, v)
        if v isa LLVM.Instruction && is_remat_addr_inst(v) && !(LLVM.parent(v) in vis_bbs) && !(v in excluded_insts)
            for op in LLVM.operands(v)
                if op isa LLVM.Instruction || op isa LLVM.Argument
                    visit(op)
                end
            end
            if !(v in remat_set)
                push!(remat_set, v)
                push!(remat_order, v)
            end
        elseif v isa LLVM.Instruction || v isa LLVM.Argument
            if !(v in compact_set)
                push!(compact_set, v)
                push!(compact_in, v)
            end
        end
    end

    for v in raw_live_in
        visit(v)
    end
    return compact_in, remat_order
end

function outline_post_early_exit_body!(mod::LLVM.Module, fn::LLVM.Function;
                                       min_insts::Int=400, min_frac::Float64=0.45,
                                       sink_geps::Bool=true)
    bbs = collect(LLVM.blocks(fn))
    n = length(bbs)
    n < 10 && return nothing
    bb_idx = Dict(bb => i for (i, bb) in enumerate(bbs))
    bb_ninst = [length(collect(LLVM.instructions(bb))) for bb in bbs]
    tot_insts = sum(bb_ninst)
    succs = [Int[] for _ in 1:n]; preds = [Int[] for _ in 1:n]
    for (i, bb) in enumerate(bbs)
        t = LLVM.terminator(bb)
        if t isa LLVM.BrInst || t isa LLVM.SwitchInst
            for s in LLVM.successors(t)
                si = bb_idx[s]; push!(succs[i], si); push!(preds[si], i)
            end
        end
    end
    ret_idx = findfirst(bb -> LLVM.terminator(bb) isa LLVM.RetInst, bbs)
    ret_idx === nothing && return nothing
    first(LLVM.instructions(bbs[ret_idx])) isa LLVM.RetInst || return nothing
    length(preds[ret_idx]) >= 3 || return nothing

    best = nothing
    for e in 2:n
        e == ret_idx && continue
        vis = Set{Int}(); q = [e]; ok = true
        while !isempty(q)
            u = popfirst!(q)
            (u in vis || u == ret_idx) && continue
            if u == 1; ok = false; break; end
            push!(vis, u)
            for v in succs[u]
                (v != ret_idx && !(v in vis)) && push!(q, v)
            end
        end
        (!ok || isempty(vis)) && continue
        for u in vis, p in preds[u]
            if !(p in vis) && u != e; ok = false; break; end
        end
        ok || continue
        any(p -> p in vis, preds[e]) && continue
        for u in vis
            LLVM.terminator(bbs[u]) isa LLVM.RetInst && (ok = false; break)
            for inst in LLVM.instructions(bbs[u])
                if inst isa LLVM.AllocaInst
                    ok = false; break
                elseif inst isa LLVM.CallInst && LLVM.called_operand(inst) isa LLVM.Function &&
                       occursin("barrier", LLVM.name(LLVM.called_operand(inst)))
                    ok = false; break
                end
            end
            ok || break
        end
        ok || continue
        early_exits_outside = [p for p in preds[ret_idx] if !(p in vis) && p != 1]
        isempty(early_exits_outside) && continue
        reg_insts = sum(bb_ninst[u] for u in vis)
        (reg_insts >= min_insts && reg_insts >= min_frac * tot_insts) || continue
        if best === nothing || reg_insts > best.reg_insts
            best = (; e, vis, reg_insts, early_exits=length(early_exits_outside))
        end
    end
    best === nothing && return nothing

    e_bb = bbs[best.e]
    ret_bb = bbs[ret_idx]
    vis_bbs = Set(bbs[u] for u in best.vis)

    e_phis = LLVM.PHIInst[]
    e_body = LLVM.Instruction[]
    for inst in LLVM.instructions(e_bb)
        inst isa LLVM.PHIInst ? push!(e_phis, inst) : push!(e_body, inst)
    end
    e_phi_set = Set{LLVM.Instruction}(e_phis)

    raw_live_in = LLVM.Value[]; in_set = Set{LLVM.Value}()
    function check_op(op)
        if op isa LLVM.Argument
            !(op in in_set) && (push!(in_set, op); push!(raw_live_in, op))
        elseif op isa LLVM.Instruction
            par = LLVM.parent(op)
            if !(par in vis_bbs) || (op in e_phi_set)
                !(op in in_set) && (push!(in_set, op); push!(raw_live_in, op))
            end
        end
    end
    for inst in e_body, op in LLVM.operands(inst); check_op(op); end
    other_vis = [bbs[u] for u in sort(collect(best.vis)) if u != best.e]
    for bb in other_vis, inst in LLVM.instructions(bb)
        ops = inst isa LLVM.PHIInst ? [v for (v, _) in LLVM.incoming(inst)] : collect(LLVM.operands(inst))
        for op in ops; check_op(op); end
    end

    live_in, remat_insts = sink_geps ? sink_live_in_geps(raw_live_in, vis_bbs, e_phi_set) : (raw_live_in, LLVM.Instruction[])

    fn_ty = LLVM.FunctionType(LLVM.VoidType(), [LLVM.value_type(v) for v in live_in])
    out_name = "gpu_cold_body_bb$(best.e)"
    callee = LLVM.Function(mod, out_name, fn_ty)
    LLVM.linkage!(callee, LLVM.API.LLVMInternalLinkage)
    push!(LLVM.function_attributes(callee), LLVM.EnumAttribute("noinline", 0))
    push!(LLVM.function_attributes(callee), LLVM.EnumAttribute("cold", 0))
    for k in ("denormal-fp-math-f32", "denormal-fp-math")
        a = get(LLVM.function_attributes(fn), k, nothing)
        a !== nothing && push!(LLVM.function_attributes(callee), LLVM.StringAttribute(k, LLVM.value(a)))
    end

    bb_map = Dict{LLVM.BasicBlock, LLVM.BasicBlock}()
    callee_entry = LLVM.BasicBlock(callee, LLVM.name(e_bb))
    bb_map[e_bb] = callee_entry
    for bb in other_vis
        bb_map[bb] = LLVM.BasicBlock(callee, LLVM.name(bb))
    end
    callee_ret_bb = LLVM.BasicBlock(callee, "cold_body_ret")
    bb_map[ret_bb] = callee_ret_bb

    val_map = Dict{LLVM.Value, LLVM.Value}()
    for (i, p) in enumerate(LLVM.parameters(callee))
        val_map[live_in[i]] = p
    end

    @dispose builder=LLVM.IRBuilder() begin
        cloned_phis = Tuple{LLVM.PHIInst, LLVM.PHIInst}[]
        LLVM.position!(builder, LLVM.at_end(callee_entry))
        for old_inst in remat_insts
            new_inst = LLVM.Instruction(LLVM.API.LLVMInstructionClone(old_inst))
            LLVM.API.LLVMInsertIntoBuilderWithName(builder, new_inst, LLVM.name(old_inst))
            val_map[old_inst] = new_inst
        end
        for old_inst in e_body
            new_inst = LLVM.Instruction(LLVM.API.LLVMInstructionClone(old_inst))
            LLVM.API.LLVMInsertIntoBuilderWithName(builder, new_inst, LLVM.name(old_inst))
            val_map[old_inst] = new_inst
        end
        for old_bb in other_vis
            LLVM.position!(builder, LLVM.at_end(bb_map[old_bb]))
            for old_inst in LLVM.instructions(old_bb)
                new_inst = LLVM.Instruction(LLVM.API.LLVMInstructionClone(old_inst))
                LLVM.API.LLVMInsertIntoBuilderWithName(builder, new_inst, LLVM.name(old_inst))
                val_map[old_inst] = new_inst
                old_inst isa LLVM.PHIInst && push!(cloned_phis, (old_inst, new_inst))
            end
        end
        LLVM.position!(builder, LLVM.at_end(callee_ret_bb))
        LLVM.ret!(builder)

        for new_bb in vcat([callee_entry], [bb_map[b] for b in other_vis])
            for new_inst in LLVM.instructions(new_bb)
                new_inst isa LLVM.PHIInst && continue
                for idx in 1:length(LLVM.operands(new_inst))
                    op = LLVM.operands(new_inst)[idx]
                    if op isa LLVM.BasicBlock && haskey(bb_map, op)
                        LLVM.operands(new_inst)[idx] = bb_map[op]
                    elseif haskey(val_map, op)
                        LLVM.operands(new_inst)[idx] = val_map[op]
                    end
                end
            end
        end
        for (old_phi, new_phi) in cloned_phis
            LLVM.position!(builder, LLVM.before(new_phi))
            fresh = LLVM.phi!(builder, LLVM.value_type(old_phi), LLVM.name(old_phi))
            for (v, ibb) in LLVM.incoming(old_phi)
                push!(LLVM.incoming(fresh), (get(val_map, v, v), get(bb_map, ibb, ibb)))
            end
            LLVM.replace_uses!(new_phi, fresh)
            val_map[old_phi] = fresh
            LLVM.erase!(new_phi)
        end

        LLVM.position!(builder, LLVM.before(e_body[1]))
        LLVM.call!(builder, fn_ty, callee, live_in)
        LLVM.br!(builder, ret_bb)
    end

    for inst in reverse(e_body)
        !isempty(LLVM.uses(inst)) && LLVM.replace_uses!(inst, LLVM.UndefValue(LLVM.value_type(inst)))
        LLVM.erase!(inst)
    end
    for bb in other_vis, inst in reverse(collect(LLVM.instructions(bb)))
        !isempty(LLVM.uses(inst)) && LLVM.replace_uses!(inst, LLVM.UndefValue(LLVM.value_type(inst)))
        LLVM.erase!(inst)
    end
    for bb in other_vis
        LLVM.erase!(bb)
    end
    for inst in reverse(remat_insts)
        isempty(LLVM.uses(inst)) && LLVM.erase!(inst)
    end

    return (; callee, e_idx=best.e, n_bbs=length(best.vis), n_insts=best.reg_insts,
              raw_in=length(raw_live_in), compact_in=length(live_in),
              sunk=length(remat_insts), early_exits=best.early_exits)
end

function find_sese_regions(fn::LLVM.Function; min_insts::Int=80, max_live_in::Int=36, max_live_out::Int=12)
    bbs = collect(LLVM.blocks(fn))
    bb_idx = Dict(bb => i for (i, bb) in enumerate(bbs))
    n = length(bbs)
    n < 4 && return Any[]
    bb_ninst = [length(collect(LLVM.instructions(bb))) for bb in bbs]
    succs = [Int[] for _ in 1:n]; preds = [Int[] for _ in 1:n]
    for (i, bb) in enumerate(bbs)
        t = LLVM.terminator(bb)
        if t isa LLVM.BrInst || t isa LLVM.SwitchInst
            for s in LLVM.successors(t)
                si = bb_idx[s]; push!(succs[i], si); push!(preds[si], i)
            end
        end
    end
    pdom = [Set(1:n) for _ in 1:n]
    for i in 1:n; isempty(succs[i]) && (pdom[i] = Set([i])); end
    changed = true
    while changed
        changed = false
        for i in n:-1:1
            isempty(succs[i]) && continue
            new_s = intersect([pdom[s] for s in succs[i]]...)
            push!(new_s, i)
            if new_s != pdom[i]; pdom[i] = new_s; changed = true; end
        end
    end
    ipdom = zeros(Int, n)
    for i in 1:n
        strict = setdiff(pdom[i], Set([i]))
        isempty(strict) && continue
        best = 0; best_sz = -1
        for c in strict; length(pdom[c]) > best_sz && (best_sz = length(pdom[c]); best = c); end
        ipdom[i] = best
    end

    cands = []
    for hdr in 2:n
        length(succs[hdr]) == 2 || continue
        m = ipdom[hdr]; m == 0 && continue
        for arm in succs[hdr]
            arm == m && continue
            vis = Set{Int}(); q = [arm]; ok = true
            while !isempty(q)
                u = popfirst!(q); (u in vis || u == m) && continue
                if u == hdr || u == 1; ok = false; break; end
                push!(vis, u)
                for v in succs[u]; (v != m && !(v in vis)) && push!(q, v); end
            end
            (!ok || isempty(vis)) && continue
            for u in vis, p in preds[u]
                (!(p in vis) && !(u == arm && p == hdr)) && (ok = false; break)
            end
            ok || continue
            has_ex = false
            for u in vis
                LLVM.terminator(bbs[u]) isa LLVM.RetInst && (ok = false; break)
                for v in succs[u]; !(v in vis) && (v == m ? (has_ex = true) : (ok = false; break)); end
                ok || break
                for inst in LLVM.instructions(bbs[u])
                    if inst isa LLVM.AllocaInst
                        ok = false; break
                    elseif inst isa LLVM.CallInst && LLVM.called_operand(inst) isa LLVM.Function &&
                           occursin("barrier", LLVM.name(LLVM.called_operand(inst)))
                        ok = false; break
                    end
                end
                ok || break
            end
            (!ok || !has_ex) && continue
            ninst = sum(bb_ninst[u] for u in vis); ninst >= min_insts || continue
            for inst in LLVM.instructions(bbs[arm])
                inst isa LLVM.PHIInst ? (length(preds[arm]) > 1 && (ok = false; break)) : break
            end
            ok || continue
            vis_bbs = Set(bbs[u] for u in vis)
            raw_in = LLVM.Value[]; in_s = Set{LLVM.Value}()
            live_out = LLVM.Instruction[]; out_s = Set{LLVM.Value}()
            for u in vis, inst in LLVM.instructions(bbs[u])
                for use in LLVM.uses(inst)
                    usr = LLVM.user(use)
                    if usr isa LLVM.Instruction && !(LLVM.parent(usr) in vis_bbs)
                        !(inst in out_s) && (push!(out_s, inst); push!(live_out, inst)); break
                    end
                end
                ops = inst isa LLVM.PHIInst ? [v for (v, _) in LLVM.incoming(inst)] : collect(LLVM.operands(inst))
                for op in ops
                    if (op isa LLVM.Instruction && !(LLVM.parent(op) in vis_bbs)) || op isa LLVM.Argument
                        !(op in in_s) && (push!(in_s, op); push!(raw_in, op))
                    end
                end
            end
            compact_in, remat_insts = sink_live_in_geps(raw_in, vis_bbs, Set{LLVM.Instruction}())
            if length(compact_in) <= max_live_in && length(live_out) <= max_live_out
                push!(cands, (; hdr, arm, exit=m, vis, vis_bbs, ninst, raw_in, live_in=compact_in, remat_insts, live_out))
            end
        end
    end
    return cands
end

function outline_sese!(mod::LLVM.Module, fn::LLVM.Function, reg, out_name::String)
    bbs = collect(LLVM.blocks(fn))
    hdr_bb = bbs[reg.hdr]; arm_bb = bbs[reg.arm]; exit_bb = bbs[reg.exit]; vis_bbs = reg.vis_bbs
    call_bb = LLVM.BasicBlock(fn, out_name * "_call")
    hdr_term = LLVM.terminator(hdr_bb)
    for idx in 1:length(LLVM.operands(hdr_term))
        LLVM.operands(hdr_term)[idx] == arm_bb && (LLVM.operands(hdr_term)[idx] = call_bb)
    end
    ordered_vis = [arm_bb]
    for u in sort(collect(reg.vis)); bbs[u] == arm_bb || push!(ordered_vis, bbs[u]); end
    exit_phis = LLVM.PHIInst[]
    for inst in LLVM.instructions(exit_bb); inst isa LLVM.PHIInst ? push!(exit_phis, inst) : break; end
    phi_outs = [(p, [(v, ibb) for (v, ibb) in LLVM.incoming(p) if ibb in vis_bbs]) for p in exit_phis]
    filter!(x -> !isempty(x[2]), phi_outs)

    raw_in = copy(reg.raw_in); in_s = Set{LLVM.Value}(raw_in)
    for (_, incs) in phi_outs, (val, _) in incs
        if (val isa LLVM.Instruction && !(LLVM.parent(val) in vis_bbs)) || val isa LLVM.Argument
            !(val in in_s) && (push!(in_s, val); push!(raw_in, val))
        end
    end
    live_in, remat_insts = sink_live_in_geps(raw_in, vis_bbs, Set{LLVM.Instruction}())

    direct_outs = LLVM.Instruction[]
    for v in reg.live_out
        for use in LLVM.uses(v)
            usr = LLVM.user(use)
            if usr isa LLVM.Instruction && !(LLVM.parent(usr) in vis_bbs) && !(usr isa LLVM.PHIInst && LLVM.parent(usr) == exit_bb)
                push!(direct_outs, v); break
            end
        end
    end
    out_tys = vcat([LLVM.value_type(p) for (p, _) in phi_outs], [LLVM.value_type(v) for v in direct_outs])
    n_out = length(out_tys)
    ret_ty = n_out == 0 ? LLVM.VoidType() : (n_out == 1 ? out_tys[1] : LLVM.StructType(out_tys))
    fn_ty = LLVM.FunctionType(ret_ty, [LLVM.value_type(v) for v in live_in])
    callee = LLVM.Function(mod, out_name, fn_ty)
    LLVM.linkage!(callee, LLVM.API.LLVMInternalLinkage)
    push!(LLVM.function_attributes(callee), LLVM.EnumAttribute("noinline", 0))
    push!(LLVM.function_attributes(callee), LLVM.EnumAttribute("cold", 0))
    for k in ("denormal-fp-math-f32", "denormal-fp-math")
        a = get(LLVM.function_attributes(fn), k, nothing)
        a !== nothing && push!(LLVM.function_attributes(callee), LLVM.StringAttribute(k, LLVM.value(a)))
    end

    bb_map = Dict{LLVM.BasicBlock, LLVM.BasicBlock}()
    for bb in ordered_vis; bb_map[bb] = LLVM.BasicBlock(callee, LLVM.name(bb)); end
    callee_ret_bb = LLVM.BasicBlock(callee, "outlined_ret")
    bb_map[exit_bb] = callee_ret_bb
    val_map = Dict{LLVM.Value, LLVM.Value}()
    for (i, p) in enumerate(LLVM.parameters(callee)); val_map[live_in[i]] = p; end

    @dispose builder=LLVM.IRBuilder() begin
        cloned_phis = Tuple{LLVM.PHIInst, LLVM.PHIInst}[]
        LLVM.position!(builder, LLVM.at_end(bb_map[arm_bb]))
        for old_inst in remat_insts
            new_inst = LLVM.Instruction(LLVM.API.LLVMInstructionClone(old_inst))
            LLVM.API.LLVMInsertIntoBuilderWithName(builder, new_inst, LLVM.name(old_inst))
            val_map[old_inst] = new_inst
        end
        for old_bb in ordered_vis
            LLVM.position!(builder, LLVM.at_end(bb_map[old_bb]))
            for old_inst in LLVM.instructions(old_bb)
                new_inst = LLVM.Instruction(LLVM.API.LLVMInstructionClone(old_inst))
                LLVM.API.LLVMInsertIntoBuilderWithName(builder, new_inst, LLVM.name(old_inst))
                val_map[old_inst] = new_inst
                old_inst isa LLVM.PHIInst && push!(cloned_phis, (old_inst, new_inst))
            end
        end
        for old_bb in ordered_vis, new_inst in LLVM.instructions(bb_map[old_bb])
            new_inst isa LLVM.PHIInst && continue
            for idx in 1:length(LLVM.operands(new_inst))
                op = LLVM.operands(new_inst)[idx]
                if op isa LLVM.BasicBlock && haskey(bb_map, op); LLVM.operands(new_inst)[idx] = bb_map[op]
                elseif haskey(val_map, op); LLVM.operands(new_inst)[idx] = val_map[op]
                end
            end
        end
        for (old_phi, new_phi) in cloned_phis
            LLVM.position!(builder, LLVM.before(new_phi))
            fresh = LLVM.phi!(builder, LLVM.value_type(old_phi), LLVM.name(old_phi))
            for (v, ibb) in LLVM.incoming(old_phi); push!(LLVM.incoming(fresh), (get(val_map, v, v), get(bb_map, ibb, ibb))); end
            LLVM.replace_uses!(new_phi, fresh); val_map[old_phi] = fresh; LLVM.erase!(new_phi)
        end
        LLVM.position!(builder, LLVM.at_end(callee_ret_bb))
        ret_vals = LLVM.Value[]
        for (old_phi, incs) in phi_outs
            if length(incs) == 1
                push!(ret_vals, get(val_map, incs[1][1], incs[1][1]))
            else
                p = LLVM.phi!(builder, LLVM.value_type(old_phi))
                for (v, ibb) in incs; push!(LLVM.incoming(p), (get(val_map, v, v), bb_map[ibb])); end
                push!(ret_vals, p)
            end
        end
        for v in direct_outs; push!(ret_vals, val_map[v]); end
        if n_out == 0; LLVM.ret!(builder)
        elseif n_out == 1; LLVM.ret!(builder, ret_vals[1])
        else
            agg = LLVM.UndefValue(ret_ty)
            for (i, rv) in enumerate(ret_vals); agg = LLVM.insert_value!(builder, agg, rv, i - 1); end
            LLVM.ret!(builder, agg)
        end
        LLVM.position!(builder, LLVM.at_end(call_bb))
        res = LLVM.call!(builder, fn_ty, callee, live_in)
        unpacked = n_out == 0 ? LLVM.Value[] : (n_out == 1 ? [res] : [LLVM.extract_value!(builder, res, i - 1) for i in 1:n_out])
        LLVM.br!(builder, exit_bb)
        for (idx, (old_phi, _)) in enumerate(phi_outs)
            old_incs = collect(LLVM.incoming(old_phi))
            LLVM.position!(builder, LLVM.before(old_phi))
            fresh = LLVM.phi!(builder, LLVM.value_type(old_phi), LLVM.name(old_phi))
            for (v, ibb) in old_incs; ibb in vis_bbs || push!(LLVM.incoming(fresh), (v, ibb)); end
            push!(LLVM.incoming(fresh), (unpacked[idx], call_bb))
            LLVM.replace_uses!(old_phi, fresh); LLVM.erase!(old_phi)
        end
        offset = length(phi_outs)
        for (i, v) in enumerate(direct_outs)
            nv = unpacked[offset + i]
            for use in collect(LLVM.uses(v))
                usr = LLVM.user(use)
                if usr isa LLVM.Instruction && !(LLVM.parent(usr) in vis_bbs)
                    for oidx in 1:length(LLVM.operands(usr))
                        LLVM.operands(usr)[oidx] == v && (LLVM.operands(usr)[oidx] = nv)
                    end
                end
            end
        end
    end
    for bb in ordered_vis, inst in reverse(collect(LLVM.instructions(bb)))
        !isempty(LLVM.uses(inst)) && LLVM.replace_uses!(inst, LLVM.UndefValue(LLVM.value_type(inst)))
        LLVM.erase!(inst)
    end
    for bb in ordered_vis; LLVM.erase!(bb); end
    return callee
end

function apply_cold_region_outliner!(mod::LLVM.Module, entry::LLVM.Function;
                                     mode::Symbol=:body, max_sese::Int=8,
                                     min_sese_insts::Int=80, max_live_in::Int=24, max_live_out::Int=12)
    mode === :none && return (body_outlined=false, raw_in=0, compact_in=0, sese_count=0)
    body_info = nothing
    if mode === :body || mode === :body_and_sese
        body_info = outline_post_early_exit_body!(mod, entry; sink_geps=true)
    end
    target_fn = body_info !== nothing ? body_info.callee : entry
    sese_cnt = 0
    if mode === :sese || mode === :body_and_sese
        for k in 1:max_sese
            cands = find_sese_regions(target_fn; min_insts=min_sese_insts,
                                      max_live_in=max_live_in, max_live_out=max_live_out)
            isempty(cands) && break
            sort!(cands; by=r -> -r.ninst)
            outline_sese!(mod, target_fn, cands[1], "gpu_cold_sese_$k")
            sese_cnt += 1
        end
    end
    return (body_outlined=(body_info !== nothing),
            raw_in=(body_info === nothing ? 0 : body_info.raw_in),
            compact_in=(body_info === nothing ? 0 : body_info.compact_in),
            sese_count=sese_cnt)
end
