# Powers of ordinary numbers
#
# libdevice's `__nv_powf` computes `x^y` as `2^(y * log2(x))`, with the logarithm as a sum of two
# numbers. Many of its instructions are for special operands, but run for all of them. Here, one
# check finds out whether `x` is a positive normal number and `y * log2(x)` at most 125, so that
# the result is a normal number too. Then a shorter sequence is enough. Other operands are left to
# `__nv_powf`, in a block of its own.
#
# There are two such sequences. Both take `x` as `2^e * m` with `m` between `sqrt(1/2)` and `sqrt(2)`,
# compute `log2(m)` from `s = 2 * (m - 1) / (m + 1)`, round `t = y * log2(x)` to an integer `i` by
# adding and subtracting `1.5 * 2^23`, evaluate a polynomial for `2^(t - i)`, and add `i`, which the
# lowest bits of the shifted number contain, to the exponent.

ir_float(x::Real) = "0x" * string(reinterpret(UInt64, Float64(Float32(x))); base=16, pad=16)
ir_float(bits::UInt32) = ir_float(reinterpret(Float32, bits))
fma_ir(a, b, c) = "call float @llvm.fma.f32(float $a, float $b, float $c)"

# The same steps as `__nv_powf`, so the same bits. `round` moves ties away from zero, unlike the
# addition, so they count as special.
const SAME_BITS = """
      ; log2(x) = hi + lo
      %e = fmul float %e_shifted, $(ir_float(2f0^-23))
      %g = fadd float %m, 1.0
      %r = call float @llvm.nvvm.rcp.approx.ftz.f(float %g)
      %f2 = fmul float %f, 2.0
      %s = fmul float %f2, %r
      %ss = fmul float %s, %s
      %p0 = $(fma_ir("%ss", ir_float(0x3a2c32e4), ir_float(0x3b52e7db)))
      %p1 = $(fma_ir("%p0", "%ss", ir_float(0x3c93bb73)))
      %p2 = $(fma_ir("%p1", "%ss", ir_float(0x3df6384f)))
      %p = fmul float %ss, %p2
      %h = $(fma_ir("%s", ir_float(0x3fb8aa3b), "%e"))
      %p3 = fmul float %p, 3.0
      %s_neg = fneg float %s
      %d = fsub float %f, %s
      %d2 = fmul float %d, 2.0
      %s_err = $(fma_ir("%s_neg", "%f", "%d2"))
      %s_lo = fmul float %r, %s_err
      %l0 = fsub float %e, %h
      %l1 = $(fma_ir("%s", ir_float(0x3fb8aa3b), "%l0"))
      %l2 = $(fma_ir("%s_lo", ir_float(0x3fb8aa3b), "%l1"))
      %l3 = $(fma_ir("%s", ir_float(0x32a55e34), "%l2"))
      %l4 = $(fma_ir("%p3", "%s_lo", "%l3"))
      %l = $(fma_ir("%p", "%s", "%l4"))
      %hi = fadd float %h, %l
      %hi_l = fsub float %hi, %h
      %lo = fsub float %l, %hi_l
      ; t + t_lo = y * log2(x). This product must not be fused into the sums below.
      %t = call float @llvm.nvvm.mul.rn.f(float %hi, float %y)
      %t_neg = fneg float %t
      %t_err = $(fma_ir("%hi", "%y", "%t_neg"))
      %t_lo = $(fma_ir("%lo", "%y", "%t_err"))
      %shifted = fadd float %t, $(ir_float(1.5f0 * 2f0^23))
      %i = fsub float %shifted, $(ir_float(1.5f0 * 2f0^23))
      %q_hi = fsub float %t, %i
      %q = fadd float %q_hi, %t_lo
      %t_size = call float @llvm.fabs.f32(float %t)
      %too_large = fcmp ugt float %t_size, 1.25e2
      %q_size = call float @llvm.fabs.f32(float %q_hi)
      %other = fcmp uge float %q_size, 5.0e-1
"""

# At most 2.8 units in the last place from the exact result for `abs(y) <= 8`. The logarithm is
# scaled by 2^23, which saves scaling `e`. Fused operations multiply it with `y` and subtract `i` at
# once, so that the product is not rounded.
const SHORTEST = """
      ; log2(x) * 2^23 = h + l
      %g = $(fma_ir("%m", "5.0e-1", "5.0e-1"))
      %r = call float @llvm.nvvm.rcp.approx.ftz.f(float %g)
      %s = fmul float %f, %r
      %s_neg = fneg float %s
      %s_err = $(fma_ir("%s_neg", "%g", "%f"))
      %s_lo = fmul float %r, %s_err
      %ss = fmul float %s, %s
      %p0 = $(fma_ir("%ss", ir_float(reinterpret(Float32, 0x3b5a7fc1) * 2f0^23), ir_float(reinterpret(Float32, 0x3c93b0c4) * 2f0^23)))
      %p1 = $(fma_ir("%p0", "%ss", ir_float(reinterpret(Float32, 0x3df63853) * 2f0^23)))
      %p = $(fma_ir("%p1", "%ss", ir_float(reinterpret(Float32, 0x32a55e34) * 2f0^23)))
      %h = $(fma_ir("%s", ir_float(reinterpret(Float32, 0x3fb8aa3b) * 2f0^23), "%e_shifted"))
      %l0 = fsub float %e_shifted, %h
      %l1 = $(fma_ir("%s", ir_float(reinterpret(Float32, 0x3fb8aa3b) * 2f0^23), "%l0"))
      %l2 = $(fma_ir("%s_lo", ir_float(reinterpret(Float32, 0x3fb8aa3b) * 2f0^23), "%l1"))
      %l = $(fma_ir("%p", "%s", "%l2"))
      %y_scaled = fmul float %y, $(ir_float(2f0^-23))
      %shifted = $(fma_ir("%h", "%y_scaled", ir_float(1.5f0 * 2f0^23)))
      %i = fsub float %shifted, $(ir_float(1.5f0 * 2f0^23))
      %i_neg = fneg float %i
      %q_hi = $(fma_ir("%h", "%y_scaled", "%i_neg"))
      %q = $(fma_ir("%l", "%y_scaled", "%q_hi"))
      %i_size = call float @llvm.fabs.f32(float %i)
      %too_large = fcmp ugt float %i_size, 1.25e2
      %y_size = call float @llvm.fabs.f32(float %y)
      %other = fcmp ugt float %y_size, 8.0
"""

ordinary_powf_ir(sequence) = """
    declare float @special_powf(float, float)
    declare float @llvm.nvvm.rcp.approx.ftz.f(float) #1
    declare float @llvm.nvvm.mul.rn.f(float, float) #1
    declare float @llvm.fma.f32(float, float, float) #1
    declare float @llvm.fabs.f32(float) #1

    define float @ordinary_powf(float %x, float %y) #0 {
      %bits = bitcast float %x to i32
      %above = add i32 %bits, -1060439283
      %e_bits = and i32 %above, -8388608
      %m_bits = sub i32 %bits, %e_bits
      %m = bitcast i32 %m_bits to float
      %e_shifted = sitofp i32 %e_bits to float
      %f = fadd float %m, -1.0
$sequence
      %z0 = $(fma_ir("%q", ir_float(0x391fcb8e), ir_float(0x3aaf85ed)))
      %z1 = $(fma_ir("%z0", "%q", ir_float(0x3c1d9856)))
      %z2 = $(fma_ir("%z1", "%q", ir_float(0x3d6357bb)))
      %z3 = $(fma_ir("%z2", "%q", ir_float(0x3e75fdec)))
      %z4 = $(fma_ir("%z3", "%q", ir_float(0x3f317218)))
      %z = $(fma_ir("%z4", "%q", "1.0"))
      %z_bits = bitcast float %z to i32
      %shifted_bits = bitcast float %shifted to i32
      %i_bits = shl i32 %shifted_bits, 23
      %usual_bits = add i32 %z_bits, %i_bits
      %usual = bitcast i32 %usual_bits to float
      %from_normal = add i32 %bits, -8388608
      %not_normal = icmp uge i32 %from_normal, 2130706432
      %other_t = or i1 %too_large, %other
      %special = or i1 %not_normal, %other_t
      br i1 %special, label %rare, label %done, !prof !0

    rare:
      %w = call float @special_powf(float %x, float %y)
      br label %done

    done:
      %result = phi float [ %usual, %0 ], [ %w, %rare ]
      ret float %result
    }

    attributes #0 = { alwaysinline nounwind }
    attributes #1 = { nounwind memory(none) }
    !0 = !{!"branch_weights", i32 1, i32 2000}
    """

"""
    split_ordinary_powers!(mod::LLVM.Module; same_bits=true)

Make calls of `__nv_powf` take a short sequence for ordinary operands. Return their number.
"""
function split_ordinary_powers!(mod::LLVM.Module; same_bits::Bool=true)
    haskey(mod.functions, "__nv_powf") || return 0
    powf = mod.functions["__nv_powf"]
    calls = [call for call in powf.users if call isa LLVM.CallInst && call.called_operand == powf]
    isempty(calls) && return 0
    snippet = parse(LLVM.Module, ordinary_powf_ir(same_bits ? SAME_BITS : SHORTEST))
    snippet.triple, snippet.datalayout = mod.triple, mod.datalayout
    link!(mod, snippet)
    # the library is internal to the module already, so the linker would not find `__nv_powf`
    special = mod.functions["special_powf"]
    replace_uses!(special, powf)
    erase!(special)
    ordinary = mod.functions["ordinary_powf"]
    ordinary.linkage = LLVM.Linkage.Internal
    for call in calls
        call.called_operand = ordinary
    end
    return length(calls)
end

function split_ordinary_powers!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module)
    target = job.config.target
    target.fastmath && return
    if target.prec_div < 2 && is_enabled(target, "F28")
        split_ordinary_powers!(mod; same_bits=false)
    elseif is_enabled(target, "F72")
        split_ordinary_powers!(mod)
    end
    return
end
