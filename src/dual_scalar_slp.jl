# Dual-Scalar SLP & WENO Mantissa Batch Reciprocal LLVM IR Passes:
# 1. `merge_twin_predicate_diamonds!` — Fuses sequential pure conditional diamonds
#    sharing an identical `i1` branch condition.
# 2. `seed_dual_scalar_slp!` — Lightweight SLP seed barrier packing twin output stores
#    `(v1, v2)` to distinct base pointers into `<2 x float>`.
# 3. `dual_scalar_pack!` — Direct isomorphic `<2 x float>` dual-scalar vectorizer for
#    Blackwell `sm_100` (`FFMA2` / `FMUL2` / `FADD2`, 0 ULP IEEE-754 bitwise exact).
# 4. `weno_mantissa_batch_rcp!` — IEEE-754 Exponent-Normalized Mantissa Batch Inversion
#    combining 3 or 6 independent `llvm.nvvm.rcp.approx.ftz.f` calls into 1 `MUFU.RCP`,
#    respecting `only_positive_weno=true` and preserving sign bit 31 unconditionally.

module DualScalarSLP

using LLVM
using LLVM.Interop

export merge_twin_predicate_diamonds!, seed_dual_scalar_slp!, dual_scalar_pack!, weno_mantissa_batch_rcp!

# ------------------------------------------------------------------------------
# Helper utilities
# ------------------------------------------------------------------------------
function _is_pure_movable(inst::LLVM.Instruction)
    inst isa LLVM.PHIInst && return false
    inst isa LLVM.TerminatorInst && return false
    inst isa LLVM.StoreInst && return false
    inst isa LLVM.FenceInst && return false
    inst isa LLVM.AtomicRMWInst && return false
    inst isa LLVM.AtomicCmpXchgInst && return false
    if inst isa LLVM.CallInst
        callee = LLVM.called_operand(inst)
        callee isa LLVM.Function || return false
        nm = LLVM.name(callee)
        return startswith(nm, "llvm.fabs") || startswith(nm, "llvm.fmuladd") ||
               startswith(nm, "llvm.fma") || startswith(nm, "llvm.maximum") ||
               startswith(nm, "llvm.minimum") || startswith(nm, "llvm.nvvm.rcp") ||
               startswith(nm, "llvm.maxnum") || startswith(nm, "llvm.minnum") ||
               startswith(nm, "llvm.copysign") || startswith(nm, "llvm.smax") ||
               startswith(nm, "llvm.smin") || startswith(nm, "llvm.umax") ||
               startswith(nm, "llvm.umin")
    end
    if inst isa LLVM.LoadInst
        return LLVM.API.LLVMGetVolatile(inst) == 0
    end
    return true
end

function _has_any_store_or_side_effect(bb::LLVM.BasicBlock)
    for inst in LLVM.instructions(bb)
        if inst isa LLVM.StoreInst || inst isa LLVM.AtomicRMWInst ||
           inst isa LLVM.AtomicCmpXchgInst || inst isa LLVM.FenceInst
            return true
        end
        if inst isa LLVM.CallInst && !_is_pure_movable(inst)
            return true
        end
    end
    return false
end

# ------------------------------------------------------------------------------
# Pass 1: Merge sequential twin-predicate conditional diamonds
# ------------------------------------------------------------------------------
function _classify_skip_diamond(bb::LLVM.BasicBlock)
    term = LLVM.terminator(bb)
    term isa LLVM.BrInst || return nothing
    LLVM.isconditional(term) || return nothing
    cond = LLVM.condition(term)
    t_bb = LLVM.successors(term)[1]
    f_bb = LLVM.successors(term)[2]
    t_term = LLVM.terminator(t_bb)
    f_term = LLVM.terminator(f_bb)
    f_preds = collect(LLVM.predecessors(f_bb))
    t_preds = collect(LLVM.predecessors(t_bb))
    if length(f_preds) == 1 && f_preds[1] == bb && f_term isa LLVM.BrInst &&
       !LLVM.isconditional(f_term) && LLVM.successors(f_term)[1] == t_bb &&
       length(t_preds) == 2 && (bb in t_preds) && (f_bb in t_preds)
        return (header=bb, cond=cond, side=f_bb, merge=t_bb, side_is_false=true)
    end
    if length(t_preds) == 1 && t_preds[1] == bb && t_term isa LLVM.BrInst &&
       !LLVM.isconditional(t_term) && LLVM.successors(t_term)[1] == f_bb &&
       length(f_preds) == 2 && (bb in f_preds) && (t_bb in f_preds)
        return (header=bb, cond=cond, side=t_bb, merge=f_bb, side_is_false=false)
    end
    return nothing
end

function _rpo_blocks(fn::LLVM.Function)
    visited = Set{LLVM.BasicBlock}()
    post = LLVM.BasicBlock[]
    function dfs(bb::LLVM.BasicBlock)
        bb in visited && return
        push!(visited, bb)
        term = LLVM.terminator(bb)
        if term isa LLVM.TerminatorInst
            for s in LLVM.successors(term)
                dfs(s)
            end
        end
        push!(post, bb)
    end
    bbs = collect(LLVM.blocks(fn))
    !isempty(bbs) && dfs(bbs[1])
    for bb in bbs
        bb in visited || dfs(bb)
    end
    return reverse(post)
end

function _replace_phi_pred!(bb::LLVM.BasicBlock, old_pred::LLVM.BasicBlock, new_pred::LLVM.BasicBlock)
    phis = LLVM.PHIInst[]
    for inst in LLVM.instructions(bb)
        inst isa LLVM.PHIInst || break
        push!(phis, inst)
    end
    for inst in phis
        inc = collect(LLVM.incoming(inst))
        any(p == old_pred for (_, p) in inc) || continue
        new_phi = LLVM.@dispose b = LLVM.IRBuilder() begin
            LLVM.position!(b, LLVM.before(inst))
            p = LLVM.phi!(b, LLVM.value_type(inst), LLVM.name(inst))
            for (v, pr) in inc
                push!(LLVM.incoming(p), (v, pr == old_pred ? new_pred : pr))
            end
            p
        end
        LLVM.replace_uses!(inst, new_phi)
        LLVM.erase!(inst)
    end
end

function merge_twin_predicate_diamonds!(fn::LLVM.Function)
    merged_count = 0
    changed = true
    while changed
        changed = false
        bbs = _rpo_blocks(fn)
        diamonds = []
        for bb in bbs
            d = _classify_skip_diamond(bb)
            d !== nothing && push!(diamonds, d)
        end
        pair = nothing
        for i in 1:length(diamonds), j in (i+1):length(diamonds)
            d1, d2 = diamonds[i], diamonds[j]
            if d1.cond == d2.cond && d1.side_is_false == d2.side_is_false
                chain = LLVM.BasicBlock[]
                cur = d1.merge
                ok = true
                visited = Set{LLVM.BasicBlock}()
                while cur != d2.header
                    if cur in visited || _has_any_store_or_side_effect(cur)
                        ok = false; break
                    end
                    push!(visited, cur)
                    push!(chain, cur)
                    cd = _classify_skip_diamond(cur)
                    if cd !== nothing
                        if _has_any_store_or_side_effect(cd.side)
                            ok = false; break
                        end
                        cur = cd.merge
                    else
                        t = LLVM.terminator(cur)
                        if t isa LLVM.BrInst && !LLVM.isconditional(t)
                            cur = LLVM.successors(t)[1]
                        else
                            ok = false; break
                        end
                    end
                end
                if ok && !_has_any_store_or_side_effect(d1.side) &&
                   !_has_any_store_or_side_effect(d2.header) && !_has_any_store_or_side_effect(d2.side)
                    pair = (d1, d2, chain)
                    break
                end
            end
        end
        pair === nothing && break
        d1, d2, chain = pair

        after_d1 = Set{LLVM.BasicBlock}(chain)
        push!(after_d1, d2.header)
        for cb in chain
            cd = _classify_skip_diamond(cb)
            cd !== nothing && push!(after_d1, cd.side)
        end
        roots = LLVM.Instruction[]
        for inst in LLVM.instructions(d2.side)
            inst isa LLVM.TerminatorInst && continue
            push!(roots, inst)
        end
        for inst in LLVM.instructions(d2.merge)
            inst isa LLVM.PHIInst || break
            for (val, pred) in LLVM.incoming(inst)
                if val isa LLVM.Instruction && (LLVM.parent(val) in after_d1)
                    push!(roots, val)
                end
            end
        end

        to_hoist = LLVM.Instruction[]
        hoist_set = Set{LLVM.Instruction}()
        can_hoist = Ref(true)
        function collect_deps(inst::LLVM.Instruction)
            inst in hoist_set && return
            pbb = LLVM.parent(inst)
            if pbb == d2.side
                for op in LLVM.operands(inst)
                    if op isa LLVM.Instruction && (LLVM.parent(op) in after_d1)
                        collect_deps(op)
                    end
                end
                return
            end
            if !(pbb in after_d1)
                return
            end
            is_cond_side = !(pbb in chain) && pbb != d2.header
            if !_is_pure_movable(inst) ||
               (is_cond_side && (inst isa LLVM.LoadInst ||
                                 LLVM.opcode(inst) in (LLVM.API.LLVMUDiv, LLVM.API.LLVMSDiv,
                                                       LLVM.API.LLVMURem, LLVM.API.LLVMSRem)))
                can_hoist[] = false
                return
            end
            for op in LLVM.operands(inst)
                if op isa LLVM.Instruction && (LLVM.parent(op) in after_d1)
                    collect_deps(op)
                    can_hoist[] || return
                end
            end
            if !(inst in hoist_set)
                push!(hoist_set, inst)
                push!(to_hoist, inst)
            end
        end
        for r in roots
            collect_deps(r)
            can_hoist[] || break
        end
        if !can_hoist[]
            break
        end

        h1_term = LLVM.terminator(d1.header)
        for inst in to_hoist
            LLVM.move!(inst, LLVM.before(h1_term))
        end

        s1_term = LLVM.terminator(d1.side)
        s2_insts = [inst for inst in LLVM.instructions(d2.side) if !(inst isa LLVM.TerminatorInst)]
        for inst in s2_insts
            LLVM.move!(inst, LLVM.before(s1_term))
        end

        m1_first = first(LLVM.instructions(d1.merge))
        d2_phis = LLVM.PHIInst[]
        for inst in LLVM.instructions(d2.merge)
            inst isa LLVM.PHIInst || break
            push!(d2_phis, inst)
        end
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            LLVM.position!(builder, LLVM.before(m1_first))
            for phi in d2_phis
                new_phi = LLVM.phi!(builder, LLVM.value_type(phi), LLVM.name(phi) * ".merged")
                inc = LLVM.incoming(phi)
                for (val, pred) in inc
                    if pred == d2.side
                        push!(LLVM.incoming(new_phi), (val, d1.side))
                    elseif pred == d2.header
                        push!(LLVM.incoming(new_phi), (val, d1.header))
                    end
                end
                LLVM.replace_uses!(phi, new_phi)
                LLVM.erase!(phi)
            end
        end

        h2_term = LLVM.terminator(d2.header)
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            LLVM.position!(builder, LLVM.before(h2_term))
            LLVM.br!(builder, d2.merge)
        end
        LLVM.erase!(h2_term)
        LLVM.erase!(d2.side)

        h2_br = LLVM.terminator(d2.header)
        m2_succs = collect(LLVM.successors(LLVM.terminator(d2.merge)))
        m2_insts = collect(LLVM.instructions(d2.merge))
        for inst in m2_insts
            LLVM.move!(inst, LLVM.before(h2_br))
        end
        LLVM.erase!(h2_br)
        for succ in unique(m2_succs)
            _replace_phi_pred!(succ, d2.merge, d2.header)
        end
        LLVM.erase!(d2.merge)

        d2_preds = collect(LLVM.predecessors(d2.header))
        if length(d2_preds) == 1
            pbb = d2_preds[1]
            pt = LLVM.terminator(pbb)
            if pt isa LLVM.BrInst && !LLVM.isconditional(pt) && LLVM.successors(pt)[1] == d2.header
                h2_succs = collect(LLVM.successors(LLVM.terminator(d2.header)))
                for inst in collect(LLVM.instructions(d2.header))
                    LLVM.move!(inst, LLVM.before(pt))
                end
                LLVM.erase!(pt)
                for succ in unique(h2_succs)
                    _replace_phi_pred!(succ, d2.header, pbb)
                end
                LLVM.erase!(d2.header)
            end
        end

        merged_count += 1
        changed = true
    end
    return merged_count
end

# ------------------------------------------------------------------------------
# Store-Pair Safety Helper (prevents RAW / WAW / barrier reordering when sinking `s1` to `s2`)
# ------------------------------------------------------------------------------
function _alias_md_set(inst::LLVM.Instruction, key::String)
    md = LLVM.metadata(inst)
    haskey(md, key) || return Set{LLVM.Metadata}()
    return Set{LLVM.Metadata}(LLVM.operands(md[key]))
end

function _mem_ops_disjoint_by_alias_md(a::LLVM.Instruction, b::LLVM.Instruction)::Bool
    sc_a = _alias_md_set(a, "alias.scope")
    na_b = _alias_md_set(b, "noalias")
    if !isempty(sc_a) && !isempty(na_b) && issubset(sc_a, na_b)
        return true
    end
    sc_b = _alias_md_set(b, "alias.scope")
    na_a = _alias_md_set(a, "noalias")
    if !isempty(sc_b) && !isempty(na_a) && issubset(sc_b, na_a)
        return true
    end
    return false
end

function _stores_safe_to_pair(bb::LLVM.BasicBlock, s1::LLVM.StoreInst, s2::LLVM.StoreInst)::Bool
    (LLVM.API.LLVMGetVolatile(s1) != 0 || LLVM.isatomic(s1)) && return false
    (LLVM.API.LLVMGetVolatile(s2) != 0 || LLVM.isatomic(s2)) && return false
    between = false
    for ins in LLVM.instructions(bb)
        if ins == s1
            between = true
            continue
        elseif ins == s2
            return true
        end
        between || continue
        if ins isa LLVM.FenceInst || ins isa LLVM.AtomicRMWInst ||
           ins isa LLVM.AtomicCmpXchgInst || ins isa LLVM.StoreInst
            return false
        elseif ins isa LLVM.CallInst
            _is_pure_movable(ins) || return false
        elseif ins isa LLVM.LoadInst
            _mem_ops_disjoint_by_alias_md(s1, ins) || return false
        end
    end
    return false
end

# ------------------------------------------------------------------------------
# Pass 2: Lightweight SLP Seed Pass
# ------------------------------------------------------------------------------
function seed_dual_scalar_slp!(mod::LLVM.Module)
    f32 = LLVM.FloatType()
    v2f32 = LLVM.VectorType(f32, 2)
    i32 = LLVM.Int32Type()
    i64 = LLVM.Int64Type()
    ft_asm = LLVM.FunctionType(i64, [i64])
    seeded = 0

    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        for bb in LLVM.blocks(fn)
            f32_stores = LLVM.StoreInst[]
            for inst in LLVM.instructions(bb)
                if inst isa LLVM.StoreInst && LLVM.value_type(LLVM.operands(inst)[1]) == f32
                    push!(f32_stores, inst)
                end
            end
            length(f32_stores) == 2 || continue
            s1, s2 = f32_stores[1], f32_stores[2]
            _stores_safe_to_pair(bb, s1, s2) || continue
            v1 = LLVM.operands(s1)[1]
            v2 = LLVM.operands(s2)[1]
            v1 == v2 && continue
            LLVM.@dispose builder = LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(s2))
                p0 = LLVM.insert_element!(builder, LLVM.PoisonValue(v2f32), v1, LLVM.ConstantInt(i32, 0))
                p1 = LLVM.insert_element!(builder, p0, v2, LLVM.ConstantInt(i32, 1))
                as_i64 = LLVM.bitcast!(builder, p1, i64)
                asm = LLVM.InlineAsm(ft_asm, "mov.b64 \$0, \$1;", "=l,l", false)
                kept = LLVM.call!(builder, ft_asm, asm, [as_i64])
                back = LLVM.bitcast!(builder, kept, v2f32)
                e0 = LLVM.extract_element!(builder, back, LLVM.ConstantInt(i32, 0))
                e1 = LLVM.extract_element!(builder, back, LLVM.ConstantInt(i32, 1))
                LLVM.operands(s1)[1] = e0
                LLVM.operands(s2)[1] = e1
                LLVM.move!(s1, LLVM.before(s2))
            end
            seeded += 1
        end
    end
    return seeded
end

# ------------------------------------------------------------------------------
# Pass 3: Direct Isomorphic `<2 x float>` Dual-Scalar Pack Pass (0 ULP Exact!)
# ------------------------------------------------------------------------------
function _call_intrinsic_name(v)
    v isa LLVM.CallInst || return nothing
    c = LLVM.called_operand(v)
    c isa LLVM.Function || return nothing
    return LLVM.name(c)
end

function _is_isomorphic_pair(a::LLVM.Value, b::LLVM.Value)
    a == b && return false
    (a isa LLVM.Instruction && b isa LLVM.Instruction) || return false
    oa, ob = LLVM.opcode(a), LLVM.opcode(b)
    oa == ob || return false
    if oa == LLVM.API.LLVMPHI
        LLVM.parent(a) == LLVM.parent(b) || return false
        ia = LLVM.incoming(a)
        ib = LLVM.incoming(b)
        length(ia) == length(ib) || return false
        preds_a = Set(p for (_, p) in ia)
        preds_b = Set(p for (_, p) in ib)
        return preds_a == preds_b
    elseif oa in (LLVM.API.LLVMFAdd, LLVM.API.LLVMFSub, LLVM.API.LLVMFMul, LLVM.API.LLVMFNeg)
        return true
    elseif oa == LLVM.API.LLVMSelect
        return LLVM.operands(a)[1] == LLVM.operands(b)[1]
    elseif oa == LLVM.API.LLVMCall
        na = _call_intrinsic_name(a)
        nb = _call_intrinsic_name(b)
        na !== nothing && na == nb || return false
        return na in ("llvm.fmuladd.f32", "llvm.fma.f32", "llvm.fabs.f32",
                      "llvm.maximum.f32", "llvm.minimum.f32", "llvm.maxnum.f32",
                      "llvm.minnum.f32", "llvm.nvvm.rcp.approx.ftz.f")
    end
    return false
end

function _inst_order_map(fn::LLVM.Function)
    bb_ord = Dict{LLVM.BasicBlock, Int}()
    inst_ord = Dict{LLVM.Instruction, Tuple{Int, Int}}()
    for (bi, bb) in enumerate(_rpo_blocks(fn))
        bb_ord[bb] = bi
        for (ii, inst) in enumerate(LLVM.instructions(bb))
            inst_ord[inst] = (bi, ii)
        end
    end
    return bb_ord, inst_ord
end

function _val_ord(v::LLVM.Value, bb_ord, inst_ord)
    if v isa LLVM.Instruction
        if haskey(inst_ord, v)
            return inst_ord[v]
        end
        pbb = LLVM.parent(v)
        bi = get(bb_ord, pbb, 0)
        ii = 0
        for ins in LLVM.instructions(pbb)
            ii += 1
            ins == v && return (bi, ii)
        end
        return (bi, ii + 1)
    end
    return (0, 0)
end

function _latest_inst(vals, bb_ord, inst_ord)
    best = nothing
    best_ord = (-1, -1)
    for v in vals
        v isa LLVM.Instruction || continue
        o = _val_ord(v, bb_ord, inst_ord)
        if o > best_ord
            best_ord = o
            best = v
        end
    end
    return best
end

function _ensure_v2_intrinsic(mod::LLVM.Module, name::String, nargs::Int)
    f32 = LLVM.FloatType()
    v2f32 = LLVM.VectorType(f32, 2)
    haskey(LLVM.functions(mod), name) && return LLVM.functions(mod)[name]
    ft = LLVM.FunctionType(v2f32, fill(v2f32, nargs))
    f = LLVM.Function(mod, name, ft)
    return f
end

function dual_scalar_pack!(mod::LLVM.Module; pack_selects::Bool=true, pack_phis::Bool=true)
    f32 = LLVM.FloatType()
    v2f32 = LLVM.VectorType(f32, 2)
    i32 = LLVM.Int32Type()
    stats = Dict{Symbol, Int}(:pairs_packed => 0, :fma => 0, :fmul => 0, :fadd => 0,
                              :fsub => 0, :fsel => 0, :phi => 0, :fabs => 0,
                              :fminmax => 0, :rcp_recurs => 0, :splats => 0, :leaves => 0)

    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        roots = Tuple{LLVM.StoreInst, LLVM.StoreInst}[]
        for bb in LLVM.blocks(fn)
            st = LLVM.StoreInst[]
            for inst in LLVM.instructions(bb)
                if inst isa LLVM.StoreInst && LLVM.value_type(LLVM.operands(inst)[1]) == f32
                    push!(st, inst)
                end
            end
            if length(st) == 2 && _stores_safe_to_pair(bb, st[1], st[2])
                push!(roots, (st[1], st[2]))
            end
        end
        isempty(roots) && continue

        bb_ord, inst_ord = _inst_order_map(fn)
        memo = Dict{Tuple{LLVM.Value, LLVM.Value}, LLVM.Value}()
        splat_memo = Dict{Tuple{LLVM.BasicBlock, LLVM.Value}, LLVM.Value}()
        in_progress = Set{Tuple{LLVM.Value, LLVM.Value}}()

        function pos_after!(builder, val_or_inst, fallback_bb)
            if val_or_inst isa LLVM.Instruction
                ip = LLVM.after_def(val_or_inst)
                if ip !== nothing
                    LLVM.position!(builder, ip)
                    return
                end
            end
            LLVM.position!(builder, LLVM.before(LLVM.terminator(fallback_bb)))
        end

        function make_splat(v::LLVM.Value, target_bb::LLVM.BasicBlock, anchor)
            if v isa LLVM.ConstantFP
                return LLVM.ConstantVector([v, v])
            end
            pbb = v isa LLVM.Instruction ? LLVM.parent(v) : target_bb
            key = (pbb, v)
            haskey(splat_memo, key) && return splat_memo[key]
            res = LLVM.@dispose b = LLVM.IRBuilder() begin
                if v isa LLVM.Instruction
                    pos_after!(b, v, pbb)
                else
                    ebb = first(LLVM.blocks(fn))
                    for ins in LLVM.instructions(ebb)
                        if !(ins isa LLVM.PHIInst)
                            LLVM.position!(b, LLVM.before(ins))
                            break
                        end
                    end
                end
                p0 = LLVM.insert_element!(b, LLVM.PoisonValue(v2f32), v, LLVM.ConstantInt(i32, 0))
                LLVM.insert_element!(b, p0, v, LLVM.ConstantInt(i32, 1))
            end
            splat_memo[key] = res
            stats[:splats] += 1
            return res
        end

        function make_leaf_pack(a::LLVM.Value, b::LLVM.Value, target_bb::LLVM.BasicBlock)
            if a isa LLVM.ConstantFP && b isa LLVM.ConstantFP
                return LLVM.ConstantVector([a, b])
            end
            stats[:leaves] += 1
            anchor = _latest_inst((a, b), bb_ord, inst_ord)
            return LLVM.@dispose builder = LLVM.IRBuilder() begin
                if anchor !== nothing
                    pos_after!(builder, anchor, target_bb)
                else
                    # Both operands are Arguments or Constants -> place at start of entry block
                    ebb = first(LLVM.blocks(fn))
                    placed = false
                    for ins in LLVM.instructions(ebb)
                        if !(ins isa LLVM.PHIInst)
                            LLVM.position!(builder, LLVM.before(ins))
                            placed = true
                            break
                        end
                    end
                    placed || LLVM.position!(builder, LLVM.before(LLVM.terminator(ebb)))
                end
                p0 = LLVM.insert_element!(builder, LLVM.PoisonValue(v2f32), a, LLVM.ConstantInt(i32, 0))
                LLVM.insert_element!(builder, p0, b, LLVM.ConstantInt(i32, 1))
            end
        end

        function align_comm(a1, a2, b1, b2)
            (a1 == b1 || a2 == b2) && return (a1, a2, b1, b2)
            (a1 == b2 || a2 == b1) && return (a1, a2, b2, b1)
            s_direct = Int(_is_isomorphic_pair(a1, b1)) + Int(_is_isomorphic_pair(a2, b2))
            s_swap   = Int(_is_isomorphic_pair(a1, b2)) + Int(_is_isomorphic_pair(a2, b1))
            return s_swap > s_direct ? (a1, a2, b2, b1) : (a1, a2, b1, b2)
        end

        function pack_pair(a::LLVM.Value, b::LLVM.Value, fallback_bb::LLVM.BasicBlock)::LLVM.Value
            if a == b
                return make_splat(a, fallback_bb, nothing)
            end
            key = (a, b)
            haskey(memo, key) && return memo[key]
            if key in in_progress
                return make_leaf_pack(a, b, fallback_bb)
            end
            if !_is_isomorphic_pair(a, b)
                v = make_leaf_pack(a, b, fallback_bb)
                memo[key] = v
                return v
            end

            push!(in_progress, key)
            anchor = _latest_inst((a, b), bb_ord, inst_ord)
            bb = LLVM.parent(anchor)
            oa = LLVM.opcode(a)
            res = nothing

            if oa == LLVM.API.LLVMPHI
                if !pack_phis
                    res = make_leaf_pack(a, b, bb)
                else
                    ia = Dict(pred => val for (val, pred) in LLVM.incoming(a))
                    ib = Dict(pred => val for (val, pred) in LLVM.incoming(b))
                    vphi = LLVM.@dispose builder = LLVM.IRBuilder() begin
                        LLVM.position!(builder, LLVM.before(first(LLVM.instructions(bb))))
                        LLVM.phi!(builder, v2f32, "v2phi")
                    end
                    memo[key] = vphi
                    for (pred, va) in ia
                        vb = ib[pred]
                        vp = pack_pair(va, vb, pred)
                        push!(LLVM.incoming(vphi), (vp, pred))
                    end
                    stats[:phi] += 1
                    stats[:pairs_packed] += 1
                    res = vphi
                end
            elseif oa == LLVM.API.LLVMFAdd
                a1, a2, b1, b2 = align_comm(LLVM.operands(a)[1], LLVM.operands(a)[2],
                                            LLVM.operands(b)[1], LLVM.operands(b)[2])
                v1 = pack_pair(a1, b1, bb)
                v2 = pack_pair(a2, b2, bb)
                anc = _latest_inst((anchor, v1, v2), bb_ord, inst_ord)
                res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                    pos_after!(builder, anc, bb)
                    LLVM.fadd!(builder, v1, v2, "v2add")
                end
                stats[:fadd] += 1; stats[:pairs_packed] += 1
            elseif oa == LLVM.API.LLVMFSub
                v1 = pack_pair(LLVM.operands(a)[1], LLVM.operands(b)[1], bb)
                v2 = pack_pair(LLVM.operands(a)[2], LLVM.operands(b)[2], bb)
                anc = _latest_inst((anchor, v1, v2), bb_ord, inst_ord)
                res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                    pos_after!(builder, anc, bb)
                    LLVM.fsub!(builder, v1, v2, "v2sub")
                end
                stats[:fsub] += 1; stats[:pairs_packed] += 1
            elseif oa == LLVM.API.LLVMFMul
                a1, a2, b1, b2 = align_comm(LLVM.operands(a)[1], LLVM.operands(a)[2],
                                            LLVM.operands(b)[1], LLVM.operands(b)[2])
                v1 = pack_pair(a1, b1, bb)
                v2 = pack_pair(a2, b2, bb)
                anc = _latest_inst((anchor, v1, v2), bb_ord, inst_ord)
                res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                    pos_after!(builder, anc, bb)
                    LLVM.fmul!(builder, v1, v2, "v2mul")
                end
                stats[:fmul] += 1; stats[:pairs_packed] += 1
            elseif oa == LLVM.API.LLVMFNeg
                v1 = pack_pair(LLVM.operands(a)[1], LLVM.operands(b)[1], bb)
                anc = _latest_inst((anchor, v1), bb_ord, inst_ord)
                res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                    pos_after!(builder, anc, bb)
                    LLVM.fneg!(builder, v1, "v2neg")
                end
                stats[:pairs_packed] += 1
            elseif oa == LLVM.API.LLVMSelect
                if !pack_selects
                    res = make_leaf_pack(a, b, bb)
                else
                    cond = LLVM.operands(a)[1]
                    vt = pack_pair(LLVM.operands(a)[2], LLVM.operands(b)[2], bb)
                    vf = pack_pair(LLVM.operands(a)[3], LLVM.operands(b)[3], bb)
                    anc = _latest_inst((anchor, cond, vt, vf), bb_ord, inst_ord)
                    res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                        pos_after!(builder, anc, bb)
                        LLVM.select!(builder, cond, vt, vf, "v2sel")
                    end
                    stats[:fsel] += 1; stats[:pairs_packed] += 1
                end
            elseif oa == LLVM.API.LLVMCall
                nm = _call_intrinsic_name(a)
                if nm in ("llvm.fmuladd.f32", "llvm.fma.f32")
                    a1, a2, b1, b2 = align_comm(LLVM.operands(a)[1], LLVM.operands(a)[2],
                                                LLVM.operands(b)[1], LLVM.operands(b)[2])
                    v1 = pack_pair(a1, b1, bb)
                    v2 = pack_pair(a2, b2, bb)
                    v3 = pack_pair(LLVM.operands(a)[3], LLVM.operands(b)[3], bb)
                    intr_nm = nm == "llvm.fmuladd.f32" ? "llvm.fmuladd.v2f32" : "llvm.fma.v2f32"
                    fintr = _ensure_v2_intrinsic(mod, intr_nm, 3)
                    ft = LLVM.function_type(fintr)
                    anc = _latest_inst((anchor, v1, v2, v3), bb_ord, inst_ord)
                    res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                        pos_after!(builder, anc, bb)
                        LLVM.call!(builder, ft, fintr, [v1, v2, v3], "v2fma")
                    end
                    stats[:fma] += 1; stats[:pairs_packed] += 1
                elseif nm == "llvm.fabs.f32"
                    v1 = pack_pair(LLVM.operands(a)[1], LLVM.operands(b)[1], bb)
                    fintr = _ensure_v2_intrinsic(mod, "llvm.fabs.v2f32", 1)
                    ft = LLVM.function_type(fintr)
                    anc = _latest_inst((anchor, v1), bb_ord, inst_ord)
                    res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                        pos_after!(builder, anc, bb)
                        LLVM.call!(builder, ft, fintr, [v1], "v2abs")
                    end
                    stats[:fabs] += 1; stats[:pairs_packed] += 1
                elseif nm in ("llvm.maximum.f32", "llvm.minimum.f32", "llvm.maxnum.f32", "llvm.minnum.f32")
                    v1 = pack_pair(LLVM.operands(a)[1], LLVM.operands(b)[1], bb)
                    v2 = pack_pair(LLVM.operands(a)[2], LLVM.operands(b)[2], bb)
                    vnm = replace(nm, ".f32" => ".v2f32")
                    fintr = _ensure_v2_intrinsic(mod, vnm, 2)
                    ft = LLVM.function_type(fintr)
                    anc = _latest_inst((anchor, v1, v2), bb_ord, inst_ord)
                    res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                        pos_after!(builder, anc, bb)
                        LLVM.call!(builder, ft, fintr, [v1, v2], "v2mm")
                    end
                    stats[:fminmax] += 1; stats[:pairs_packed] += 1
                elseif nm == "llvm.nvvm.rcp.approx.ftz.f"
                    vin = pack_pair(LLVM.operands(a)[1], LLVM.operands(b)[1], bb)
                    f_rcp = LLVM.called_operand(a)
                    ft_rcp = LLVM.function_type(f_rcp)
                    anc = _latest_inst((anchor, vin), bb_ord, inst_ord)
                    res = LLVM.@dispose builder = LLVM.IRBuilder() begin
                        pos_after!(builder, anc, bb)
                        e0 = LLVM.extract_element!(builder, vin, LLVM.ConstantInt(i32, 0))
                        e1 = LLVM.extract_element!(builder, vin, LLVM.ConstantInt(i32, 1))
                        r0 = LLVM.call!(builder, ft_rcp, f_rcp, [e0], "rcp0")
                        r1 = LLVM.call!(builder, ft_rcp, f_rcp, [e1], "rcp1")
                        p0 = LLVM.insert_element!(builder, LLVM.PoisonValue(v2f32), r0, LLVM.ConstantInt(i32, 0))
                        LLVM.insert_element!(builder, p0, r1, LLVM.ConstantInt(i32, 1))
                    end
                    stats[:rcp_recurs] += 1
                else
                    res = make_leaf_pack(a, b, bb)
                end
            else
                res = make_leaf_pack(a, b, bb)
            end

            delete!(in_progress, key)
            memo[key] = res
            return res
        end

        for (s1, s2) in roots
            v1 = LLVM.operands(s1)[1]
            v2 = LLVM.operands(s2)[1]
            bb = LLVM.parent(s2)
            vpair = pack_pair(v1, v2, bb)
            LLVM.@dispose builder = LLVM.IRBuilder() begin
                # Ensure extracts dominate both stores and are dominated by vpair
                if vpair isa LLVM.Instruction && LLVM.parent(vpair) == bb &&
                   _val_ord(vpair, bb_ord, inst_ord) > _val_ord(s2, bb_ord, inst_ord)
                    pos_after!(builder, vpair, bb)
                    e0 = LLVM.extract_element!(builder, vpair, LLVM.ConstantInt(i32, 0))
                    e1 = LLVM.extract_element!(builder, vpair, LLVM.ConstantInt(i32, 1))
                    LLVM.operands(s1)[1] = e0
                    LLVM.operands(s2)[1] = e1
                    LLVM.move!(s1, LLVM.after(e1))
                    LLVM.move!(s2, LLVM.after(s1))
                else
                    LLVM.position!(builder, LLVM.before(s2))
                    e0 = LLVM.extract_element!(builder, vpair, LLVM.ConstantInt(i32, 0))
                    e1 = LLVM.extract_element!(builder, vpair, LLVM.ConstantInt(i32, 1))
                    LLVM.operands(s1)[1] = e0
                    LLVM.operands(s2)[1] = e1
                    LLVM.move!(s1, LLVM.before(s2))
                end
            end
        end

        dce_changed = true
        while dce_changed
            dce_changed = false
            for bb in reverse(collect(LLVM.blocks(fn)))
                for inst in reverse(collect(LLVM.instructions(bb)))
                    if isempty(LLVM.uses(inst)) && _is_pure_movable(inst) && !(inst isa LLVM.LoadInst)
                        LLVM.erase!(inst)
                        dce_changed = true
                    end
                end
            end
        end
    end
    return stats
end

# ------------------------------------------------------------------------------
# Pass 4: IEEE-754 Exponent-Normalized Mantissa Batch Inversion (`MUFU.RCP` Diet)
# ------------------------------------------------------------------------------
function _depends_on_any(val::LLVM.Value, targets::Set{LLVM.Instruction}, bb::LLVM.BasicBlock, memo::Dict{LLVM.Value, Bool})
    haskey(memo, val) && return memo[val]
    if !(val isa LLVM.Instruction) || LLVM.parent(val) != bb
        memo[val] = false
        return false
    end
    if val in targets
        memo[val] = true
        return true
    end
    memo[val] = false
    for op in LLVM.operands(val)
        if _depends_on_any(op, targets, bb, memo)
            memo[val] = true
            return true
        end
    end
    return false
end

# Prove `val >= 0.0f0` (finite non-negative Float32) statically from SSA structure.
function _is_provably_nonneg(val::LLVM.Value, depth::Int=0)::Bool
    depth > 12 && return false
    if val isa LLVM.ConstantFP
        v = convert(Float32, val)
        return isfinite(v) && v >= 0.0f0
    elseif val isa LLVM.FreezeInst
        return _is_provably_nonneg(LLVM.operands(val)[1], depth + 1)
    elseif val isa LLVM.FMulInst
        a, b = LLVM.operands(val)[1], LLVM.operands(val)[2]
        return a == b || (_is_provably_nonneg(a, depth + 1) && _is_provably_nonneg(b, depth + 1))
    elseif val isa LLVM.FAddInst
        a, b = LLVM.operands(val)[1], LLVM.operands(val)[2]
        return _is_provably_nonneg(a, depth + 1) && _is_provably_nonneg(b, depth + 1)
    elseif val isa LLVM.SelectInst
        return _is_provably_nonneg(LLVM.operands(val)[2], depth + 1) &&
               _is_provably_nonneg(LLVM.operands(val)[3], depth + 1)
    elseif val isa LLVM.CallInst
        nm = _call_intrinsic_name(val)
        nm === nothing && return false
        if nm == "llvm.fabs.f32"
            return true
        elseif nm in ("llvm.fma.f32", "llvm.fmuladd.f32")
            a, b, c = LLVM.operands(val)[1], LLVM.operands(val)[2], LLVM.operands(val)[3]
            return _is_provably_nonneg(c, depth + 1) &&
                   (a == b || (_is_provably_nonneg(a, depth + 1) && _is_provably_nonneg(b, depth + 1)))
        elseif nm in ("llvm.maximum.f32", "llvm.maxnum.f32")
            a, b = LLVM.operands(val)[1], LLVM.operands(val)[2]
            return _is_provably_nonneg(a, depth + 1) || _is_provably_nonneg(b, depth + 1)
        elseif nm == "llvm.nvvm.rcp.approx.ftz.f"
            return _is_provably_positive_weno_denom(LLVM.operands(val)[1], depth + 1)
        end
    end
    return false
end

# Prove `val >= floatmin(Float32) > 0` (strictly positive normal WENO denominator such as
# `beta_k + max(1e-8 * tau, floatmin)` or `alpha_0 + alpha_1 + alpha_2`).
function _is_provably_positive_weno_denom(val::LLVM.Value, depth::Int=0)::Bool
    depth > 12 && return false
    if val isa LLVM.ConstantFP
        v = convert(Float32, val)
        return isfinite(v) && v >= floatmin(Float32)
    elseif val isa LLVM.FreezeInst
        return _is_provably_positive_weno_denom(LLVM.operands(val)[1], depth + 1)
    elseif val isa LLVM.FAddInst
        a, b = LLVM.operands(val)[1], LLVM.operands(val)[2]
        return (_is_provably_positive_weno_denom(a, depth + 1) && _is_provably_nonneg(b, depth + 1)) ||
               (_is_provably_nonneg(a, depth + 1) && _is_provably_positive_weno_denom(b, depth + 1))
    elseif val isa LLVM.FMulInst
        a, b = LLVM.operands(val)[1], LLVM.operands(val)[2]
        is_ge_one(v) = v isa LLVM.ConstantFP && (fv = convert(Float32, v); isfinite(fv) && fv >= 1.0f0)
        return (is_ge_one(a) && _is_provably_positive_weno_denom(b, depth + 1)) ||
               (is_ge_one(b) && _is_provably_positive_weno_denom(a, depth + 1))
    elseif val isa LLVM.SelectInst
        return _is_provably_positive_weno_denom(LLVM.operands(val)[2], depth + 1) &&
               _is_provably_positive_weno_denom(LLVM.operands(val)[3], depth + 1)
    elseif val isa LLVM.CallInst
        nm = _call_intrinsic_name(val)
        nm === nothing && return false
        if nm in ("llvm.maximum.f32", "llvm.maxnum.f32")
            a, b = LLVM.operands(val)[1], LLVM.operands(val)[2]
            return _is_provably_positive_weno_denom(a, depth + 1) ||
                   _is_provably_positive_weno_denom(b, depth + 1)
        elseif nm in ("llvm.fma.f32", "llvm.fmuladd.f32")
            a, b, c = LLVM.operands(val)[1], LLVM.operands(val)[2], LLVM.operands(val)[3]
            return _is_provably_positive_weno_denom(c, depth + 1) &&
                   (a == b || (_is_provably_nonneg(a, depth + 1) && _is_provably_nonneg(b, depth + 1)))
        elseif nm == "llvm.nvvm.rcp.approx.ftz.f"
            return _is_provably_positive_weno_denom(LLVM.operands(val)[1], depth + 1)
        end
    end
    return false
end

function weno_mantissa_batch_rcp!(mod::LLVM.Module; batch_size::Int=3, only_positive_weno::Bool=true)
    f32 = LLVM.FloatType()
    i32 = LLVM.Int32Type()
    c_sign_mask = LLVM.ConstantInt(i32, reinterpret(Int32, UInt32(0x80000000)))
    c_mant_mask = LLVM.ConstantInt(i32, Int32(0x007fffff))
    c_exp_mask  = LLVM.ConstantInt(i32, Int32(0x7f800000))
    c_one_bits  = LLVM.ConstantInt(i32, Int32(0x3f800000))
    c_inv_exp   = LLVM.ConstantInt(i32, Int32(0x7f000000))

    total_rcp_before = 0
    total_rcp_after  = 0
    batches_formed   = 0

    for fn in LLVM.functions(mod)
        isempty(LLVM.blocks(fn)) && continue
        for bb in LLVM.blocks(fn)
            rcps = LLVM.CallInst[]
            skipped = 0
            for inst in LLVM.instructions(bb)
                if _call_intrinsic_name(inst) == "llvm.nvvm.rcp.approx.ftz.f"
                    total_rcp_before += 1
                    if only_positive_weno && !_is_provably_positive_weno_denom(LLVM.operands(inst)[1])
                        skipped += 1
                    else
                        push!(rcps, inst)
                    end
                end
            end
            total_rcp_after += skipped
            length(rcps) < 2 && (total_rcp_after += length(rcps); continue)

            waves = Vector{LLVM.CallInst}[]
            remaining = copy(rcps)
            while !isempty(remaining)
                wave = LLVM.CallInst[]
                next_rem = LLVM.CallInst[]
                wave_set = Set{LLVM.Instruction}()
                for r in remaining
                    arg = LLVM.operands(r)[1]
                    if !_depends_on_any(arg, wave_set, bb, Dict{LLVM.Value, Bool}()) &&
                       !_depends_on_any(arg, Set{LLVM.Instruction}(next_rem), bb, Dict{LLVM.Value, Bool}())
                        push!(wave, r)
                        push!(wave_set, r)
                    else
                        push!(next_rem, r)
                    end
                end
                if isempty(wave)
                    push!(waves, [popfirst!(remaining)])
                else
                    push!(waves, wave)
                    remaining = next_rem
                end
            end

            f_rcp = LLVM.called_operand(rcps[1])
            ft_rcp = LLVM.function_type(f_rcp)

            for wave in waves
                idx = 1
                while idx <= length(wave)
                    rem = length(wave) - idx + 1
                    k = rem >= batch_size ? batch_size : (rem >= 2 ? rem : 1)
                    if k == 1
                        total_rcp_after += 1
                        idx += 1
                        continue
                    end
                    chunk = wave[idx:(idx + k - 1)]
                    bb_insts = collect(LLVM.instructions(bb))
                    pos_map = Dict(ins => p for (p, ins) in enumerate(bb_insts))
                    sort!(chunk; by = r -> pos_map[r])
                    first_pos = pos_map[chunk[1]]
                    last_pos  = pos_map[chunk[end]]
                    anchor    = chunk[end]
                    dep_set = Set{LLVM.Instruction}(chunk[1:(k-1)])
                    to_sink = LLVM.Instruction[]
                    for p in (first_pos+1):(last_pos-1)
                        ins = bb_insts[p]
                        ins in dep_set && continue
                        if any((op isa LLVM.Instruction && op in dep_set) for op in LLVM.operands(ins))
                            push!(dep_set, ins)
                            push!(to_sink, ins)
                        end
                    end
                    if !all(ins -> _is_pure_movable(ins) && !(ins isa LLVM.LoadInst), to_sink)
                        total_rcp_after += k
                        idx += k
                        continue
                    end
                    sink_anchor = anchor
                    for ins in to_sink
                        LLVM.move!(ins, LLVM.after(sink_anchor))
                        sink_anchor = ins
                    end
                    LLVM.@dispose builder = LLVM.IRBuilder() begin
                        LLVM.position!(builder, LLVM.before(anchor))
                        ms = LLVM.Value[]
                        inv2es = LLVM.Value[]
                        for r in chunk
                            x = LLVM.operands(r)[1]
                            xb = LLVM.bitcast!(builder, x, i32)
                            # Always preserve sign bit 31 so negative denominators never lose their sign!
                            sign_bit = LLVM.and!(builder, xb, c_sign_mask)
                            mb = LLVM.or!(builder, LLVM.and!(builder, xb, c_mant_mask), c_one_bits)
                            mf = LLVM.bitcast!(builder, mb, f32)
                            eb = LLVM.and!(builder, xb, c_exp_mask)
                            ieb = LLVM.or!(builder, LLVM.sub!(builder, c_inv_exp, eb), sign_bit)
                            ief = LLVM.bitcast!(builder, ieb, f32)
                            push!(ms, mf)
                            push!(inv2es, ief)
                        end
                        pref = LLVM.Value[ms[1]]
                        for j in 2:k
                            push!(pref, LLVM.fmul!(builder, pref[j-1], ms[j]))
                        end
                        inv_all = LLVM.call!(builder, ft_rcp, f_rcp, [pref[k]], "batch_rcp")
                        cur_inv = inv_all
                        inv_ms = Vector{LLVM.Value}(undef, k)
                        for j in k:-1:2
                            inv_ms[j] = LLVM.fmul!(builder, cur_inv, pref[j-1])
                            cur_inv = LLVM.fmul!(builder, cur_inv, ms[j])
                        end
                        inv_ms[1] = cur_inv
                        for j in 1:k
                            res_j = LLVM.fmul!(builder, inv_ms[j], inv2es[j])
                            LLVM.replace_uses!(chunk[j], res_j)
                        end
                    end
                    for r in chunk
                        LLVM.erase!(r)
                    end
                    total_rcp_after += 1
                    batches_formed += 1
                    idx += k
                end
            end
        end
    end
    return (before=total_rcp_before, after=total_rcp_after, batches=batches_formed)
end

end # module DualScalarSLP
