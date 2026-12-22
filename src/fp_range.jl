# Range analysis of `float` values, and the simplifications it proves
#
# Physical code guards against values that cannot occur: a power checks for a negative base,
# a division rescales a subnormal divisor. LLVM drops such a guard only if a single known bit
# decides it. This analysis follows intervals through arithmetic, branches and loops instead.
#
# The bounds hold for the value the device computes, however it evaluates the IR:
#  - each bound is rounded outwards from the exact result, so it also holds if the back-end
#    fuses a multiplication into an addition;
#  - where a function flushes subnormals, a range that has any also has zero.

"""
    FPRange(lo, hi, absmin, nan, negzero)

The values a `float` can have: numbers in `[lo, hi]` that are at least `absmin` away from zero,
NaN if `nan` is set, and `-0.0` only if `negzero` is set. `lo > hi` if it cannot be a number.
"""
struct FPRange
    lo::Float32
    hi::Float32
    absmin::Float32
    nan::Bool
    negzero::Bool
end

const FP_ANY = FPRange(-Inf32, Inf32, 0f0, true, true)
const FP_NONE = FPRange(Inf32, -Inf32, Inf32, false, false)

# the smallest range with these properties
function fp_range(lo::Float32, hi::Float32; absmin::Float32=0f0, nan::Bool=false,
                  negzero::Bool=true)
    lo > hi && return FPRange(Inf32, -Inf32, Inf32, nan, false)
    absmin = max(absmin, lo, -hi, 0f0)
    # a range on one side of the gap around zero starts at the gap
    if absmin > 0
        if lo > -absmin
            lo = max(lo, absmin)
        end
        if hi < absmin
            hi = min(hi, -absmin)
        end
        lo > hi && return FPRange(Inf32, -Inf32, Inf32, nan, false)
    end
    return FPRange(lo, hi, absmin, nan, negzero && absmin == 0)
end

fp_constant(x::Float32) = isnan(x) ? FPRange(Inf32, -Inf32, Inf32, true, false) :
                                     FPRange(x, x, abs(x), false, x === -0f0)

has_number(r::FPRange) = r.lo <= r.hi
has_zero(r::FPRange) = has_number(r) && r.absmin == 0
is_finite(r::FPRange) = !r.nan && -Inf32 < r.lo && r.hi < Inf32
largest_magnitude(r::FPRange) = has_number(r) ? max(abs(r.lo), abs(r.hi)) : 0f0

function Base.in(x::Float32, r::FPRange)
    isnan(x) && return r.nan
    x === -0f0 && !r.negzero && return false
    return r.lo <= x <= r.hi && abs(x) >= r.absmin
end

function Base.union(a::FPRange, b::FPRange)
    return FPRange(min(a.lo, b.lo), max(a.hi, b.hi), min(a.absmin, b.absmin),
                   a.nan | b.nan, a.negzero | b.negzero)
end

function Base.issubset(a::FPRange, b::FPRange)
    (a.nan && !b.nan) && return false
    has_number(a) || return true
    return b.lo <= a.lo && a.hi <= b.hi && b.absmin <= a.absmin && (b.negzero || !a.negzero)
end

# a function that flushes subnormals can replace any of them by a zero of the same sign
function flushed(r::FPRange, ftz::Bool)
    (ftz && has_number(r) && r.absmin < floatmin(Float32)) || return r
    r.lo == 0 == r.hi && return r
    lo = 0 < r.lo < floatmin(Float32) ? 0f0 : r.lo
    hi = -floatmin(Float32) < r.hi < 0 ? 0f0 : r.hi
    return FPRange(lo, hi, 0f0, r.nan, r.negzero | (r.lo < 0))
end


## arithmetic

rounded_down(x::Float64) = Float32(x, RoundDown)
rounded_up(x::Float64) = Float32(x, RoundUp)

# bounds of an exact sum; adding two doubles can round, by an error that is itself a double
function sum_bound(a::Float64, b::Float64, direction)
    s = a + b
    isfinite(s) || return Float32(s)
    t = s - a
    err = (a - (s - t)) + (b - t)
    if direction === RoundDown
        rounded_down(err < 0 ? prevfloat(s) : s)
    else
        rounded_up(err > 0 ? nextfloat(s) : s)
    end
end

# widen by `n` units in the last place, for operations that are not correctly rounded
widened_down(x::Float32, n::Int) = isfinite(x) ? prevfloat(x, n) : x
widened_up(x::Float32, n::Int) = isfinite(x) ? nextfloat(x, n) : x

# products and quotients treat 0 * Inf, 0 / 0 and Inf / Inf separately, as these give NaN
bound_product(x::Float64, y::Float64) = (x == 0 || y == 0) ? 0.0 : x * y

range_neg(r::FPRange) =
    has_number(r) ? fp_range(-r.hi, -r.lo; r.absmin, r.nan, negzero=has_zero(r)) : r

function range_abs(r::FPRange)
    has_number(r) || return r
    return fp_range(r.absmin, largest_magnitude(r); r.absmin, r.nan, negzero=false)
end

# with `fused`, one operand is a product that is not rounded before it is added
function range_add(a::FPRange, b::FPRange; fused::Bool=false)
    nan = a.nan | b.nan | (a.hi == Inf32 && b.lo == -Inf32) | (a.lo == -Inf32 && b.hi == Inf32)
    (has_number(a) && has_number(b)) || return fp_range(Inf32, -Inf32; nan)
    lo = a.lo == -Inf32 || b.lo == -Inf32 ? -Inf32 :
         sum_bound(Float64(a.lo), Float64(b.lo), RoundDown)
    hi = a.hi == Inf32 || b.hi == Inf32 ? Inf32 :
         sum_bound(Float64(a.hi), Float64(b.hi), RoundUp)
    # opposite numbers cancel to +0, so -0 takes two negative zeros, unless the exact sum is
    # negative but underflows, which only a fused product is small enough for
    negzero = (a.negzero & b.negzero) | (fused && lo < 0)
    return fp_range(lo, hi; nan, negzero)
end

function range_mul(a::FPRange, b::FPRange)
    nan = a.nan | b.nan | (has_zero(a) && largest_magnitude(b) == Inf32) |
          (has_zero(b) && largest_magnitude(a) == Inf32)
    (has_number(a) && has_number(b)) || return fp_range(Inf32, -Inf32; nan)
    x1, x2, y1, y2 = Float64(a.lo), Float64(a.hi), Float64(b.lo), Float64(b.hi)
    p = (bound_product(x1, y1), bound_product(x1, y2), bound_product(x2, y1), bound_product(x2, y2))
    absmin = rounded_down(bound_product(Float64(a.absmin), Float64(b.absmin)))
    # a product can also underflow to -0, unless both factors have the same sign
    negzero = !(a.lo >= 0 && b.lo >= 0 && !a.negzero && !b.negzero) &&
              !(a.hi <= 0 && b.hi <= 0 && !has_positive_zero(a) && !has_positive_zero(b))
    return fp_range(rounded_down(minimum(p)), rounded_up(maximum(p)); absmin, nan, negzero)
end

# we do not track positive zeros, so any zero can be one
has_positive_zero(r::FPRange) = has_zero(r)

function range_square(r::FPRange)
    has_number(r) || return r
    lo = rounded_down(Float64(r.absmin)^2)
    hi = rounded_up(Float64(largest_magnitude(r))^2)
    return fp_range(lo, hi; r.nan, negzero=false)
end

# the divisors whose reciprocal is a normal number
const NORMAL_RECIPROCAL = (2f0^-126, 2f0^126)

# `ulps` covers a lowering that is less accurate than IEEE division
function range_div(a::FPRange, b::FPRange; ulps::Int=2)
    a_max, b_max = largest_magnitude(a), largest_magnitude(b)
    nan = a.nan | b.nan | (has_zero(a) && has_zero(b)) | (a_max == Inf32 && b_max == Inf32)
    (has_number(a) && has_number(b)) || return fp_range(Inf32, -Inf32; nan)
    if NORMAL_RECIPROCAL[1] <= b.absmin && b_max <= NORMAL_RECIPROCAL[2]
        hi = widened_up(rounded_up(a_max == Inf32 ? Inf : Float64(a_max) / Float64(b.absmin)), ulps)
        lo = max(widened_down(rounded_down(Float64(a.absmin) / Float64(b_max)), ulps), 0f0)
    else
        # multiplying with the reciprocal can give 0 or Inf instead, or NaN for a zero
        lo, hi = 0f0, Inf32
        nan |= has_zero(a)
    end
    positive = (a.hi >= 0 && b.hi >= 0) || (a.lo <= 0 && b.lo <= 0)
    negative = (a.lo < 0 || a.negzero) && b.hi >= 0 || (b.lo < 0 || b.negzero) && a.hi >= 0
    return fp_range(negative ? -hi : lo, positive ? hi : -lo; absmin=lo, nan, negzero=negative)
end

function range_sqrt(r::FPRange; ulps::Int=1)
    nan = r.nan | (r.lo < 0)
    (has_number(r) && r.hi >= 0) || return fp_range(Inf32, -Inf32; nan)
    lo = widened_down(rounded_down(sqrt(max(Float64(r.lo), Float64(r.absmin), 0.0))), ulps)
    hi = widened_up(rounded_up(sqrt(Float64(r.hi))), ulps)
    return fp_range(max(lo, 0f0), hi; nan, r.negzero)
end

# an increasing function `f` with results in [floor, ceiling]
function range_increasing(f, r::FPRange, ulps::Int, floor::Float32, ceiling::Float32;
                          nan::Bool=r.nan)
    has_number(r) || return fp_range(Inf32, -Inf32; nan)
    lo = widened_down(rounded_down(f(Float64(r.lo))), ulps)
    hi = widened_up(rounded_up(f(Float64(r.hi))), ulps)
    return fp_range(clamp(lo, floor, ceiling), clamp(hi, floor, ceiling); nan)
end

function range_log(f, r::FPRange, ulps::Int)
    nan = r.nan | (r.lo < 0)
    (has_number(r) && r.hi >= 0) || return fp_range(Inf32, -Inf32; nan)
    lo = widened_down(rounded_down(f(max(Float64(r.lo), 0.0))), ulps)
    hi = widened_up(rounded_up(f(Float64(r.hi))), ulps)
    # near 1 the result is close to 0, where units in the last place are too small a margin
    return fp_range(lo - 1f-6, hi + 1f-6; nan)
end

function range_pow(x::FPRange, y::FPRange)
    positive = x.lo >= 0 && !x.negzero && !x.nan && !y.nan && has_number(x) && has_number(y)
    positive || return FP_ANY
    # x^y is monotonic in each argument, so its extremes are at the corners
    corners = (Float64(x.lo)^Float64(y.lo), Float64(x.lo)^Float64(y.hi),
               Float64(x.hi)^Float64(y.lo), Float64(x.hi)^Float64(y.hi))
    lo, hi = extrema(corners)
    if x.lo <= 1 <= x.hi || y.lo <= 0 <= y.hi
        lo, hi = min(lo, 1.0), max(hi, 1.0)
    end
    return fp_range(max(widened_down(rounded_down(lo), 16), 0f0),
                    widened_up(rounded_up(hi), 16); negzero=false)
end

# the largest and smallest of two values. `propagate` says what a NaN operand does: it is the
# result (`llvm.maximum`), or the other operand is (`llvm.maxnum`), which may then be a zero of
# either sign.
function range_max(a::FPRange, b::FPRange; propagate::Bool)
    (has_number(a) && has_number(b)) || return propagate ? fp_range(Inf32, -Inf32; nan=true) :
                                                            union(a, b)
    r = fp_range(max(a.lo, b.lo), max(a.hi, b.hi); absmin=min(a.absmin, b.absmin),
                 nan=propagate ? a.nan | b.nan : a.nan & b.nan,
                 negzero=propagate ? (a.negzero && b.lo <= 0 && (b.negzero || b.lo < 0)) ||
                                     (b.negzero && a.lo <= 0 && (a.negzero || a.lo < 0)) :
                                     a.negzero | b.negzero)
    propagate && return r
    # the operand next to a NaN passes through unchanged
    a.nan && (r = union(r, FPRange(b.lo, b.hi, b.absmin, false, b.negzero)))
    b.nan && (r = union(r, FPRange(a.lo, a.hi, a.absmin, false, a.negzero)))
    return r
end

# A function that flushes subnormals compares them as zeros, but if the back-end expands `min` or
# `max` to a comparison and a selection, the operand it picks can be a subnormal still.
function include_unflushed(r::FPRange, a::FPRange, b::FPRange)
    largest = prevfloat(floatmin(Float32))
    has_number(a) && has_number(b) && max(a.absmin, b.absmin) <= largest || return r
    lo, hi = max(min(a.lo, b.lo), -largest), min(max(a.hi, b.hi), largest)
    return union(r, FPRange(lo, hi, 0f0, false, lo < 0 || a.negzero || b.negzero))
end

range_min(a::FPRange, b::FPRange; propagate::Bool) =
    minmax_negzero(range_neg(range_max(range_neg(a), range_neg(b); propagate)), a, b)

# negating twice forgets the sign of a zero
minmax_negzero(r::FPRange, a::FPRange, b::FPRange) =
    FPRange(r.lo, r.hi, r.absmin, r.nan, r.absmin == 0 && (a.negzero | b.negzero))

function range_copysign(magnitude::FPRange, sign::FPRange)
    r = range_abs(magnitude)
    has_number(r) || return r
    if !sign.nan && has_number(sign)
        sign.lo >= 0 && !sign.negzero && return r
        sign.hi < 0 && return range_neg(r)
    end
    return fp_range(-r.hi, r.hi; r.absmin, r.nan)
end


## comparisons

const RP = LLVM.RealPredicate
const IP = LLVM.IntPredicate

const ORDERED_PREDICATES = (RP.OEQ, RP.OGT, RP.OGE, RP.OLT, RP.OLE, RP.ONE, RP.ORD)

inverse_predicate(p::RP.T) =
    p == RP.OEQ ? RP.UNE : p == RP.UNE ? RP.OEQ : p == RP.OGT ? RP.ULE : p == RP.ULE ? RP.OGT :
    p == RP.OGE ? RP.ULT : p == RP.ULT ? RP.OGE : p == RP.OLT ? RP.UGE : p == RP.UGE ? RP.OLT :
    p == RP.OLE ? RP.UGT : p == RP.UGT ? RP.OLE : p == RP.ONE ? RP.UEQ : p == RP.UEQ ? RP.ONE :
    p == RP.ORD ? RP.UNO : p == RP.UNO ? RP.ORD :
    p == RP.True ? RP.False : RP.True

# the outcome of a comparison between numbers, or `nothing` if it depends on the values
function decide_numbers(p::RP.T, a::FPRange, b::FPRange)
    if p in (RP.ORD, RP.UNO)
        return p == RP.ORD
    elseif p in (RP.OLT, RP.ULT)
        a.hi < b.lo && return true
        a.lo >= b.hi && return false
    elseif p in (RP.OLE, RP.ULE)
        a.hi <= b.lo && return true
        a.lo > b.hi && return false
    elseif p in (RP.OGT, RP.UGT)
        return decide_numbers(RP.OLT, b, a)
    elseif p in (RP.OGE, RP.UGE)
        return decide_numbers(RP.OLE, b, a)
    else
        equal = p in (RP.OEQ, RP.UEQ)
        a.lo == a.hi == b.lo == b.hi && return equal
        apart = a.hi < b.lo || b.hi < a.lo || a.absmin > largest_magnitude(b) ||
                b.absmin > largest_magnitude(a)
        apart && return !equal
    end
    return nothing
end

"""
    decide(predicate, a::FPRange, b::FPRange)

Return the result that comparing any value in `a` with any value in `b` has, or `nothing` if it
is not always the same.
"""
function decide(p::RP.T, a::FPRange, b::FPRange)
    p == RP.True && return true
    p == RP.False && return false
    unordered = !(p in ORDERED_PREDICATES)      # the result if an operand is NaN
    numbers = has_number(a) && has_number(b)
    may_nan = a.nan | b.nan
    numbers || return may_nan ? unordered : nothing
    result = decide_numbers(p, a, b)
    may_nan && result !== unordered && return nothing
    return result
end

"""
    refine(r::FPRange, predicate, other::FPRange; ftz=false)

Return the values in `r` for which the comparison with some value in `other` is true.
"""
function refine(r::FPRange, p::RP.T, other::FPRange; ftz::Bool=false)
    p == RP.True && return r
    p == RP.False && return FP_NONE
    ordered = p in ORDERED_PREDICATES
    other = flushed(other, ftz)
    # any value compares unordered with NaN
    !ordered && other.nan && return r
    nan = r.nan & !ordered
    p == RP.UNO && return fp_range(Inf32, -Inf32; nan)
    (has_number(r) && has_number(other)) || return fp_range(Inf32, -Inf32; nan)
    lo, hi, absmin = r.lo, r.hi, r.absmin
    if p in (RP.OLT, RP.ULT)
        hi = min(hi, other.hi == -Inf32 ? -Inf32 : prevfloat(other.hi))
        other.hi == -Inf32 && return fp_range(Inf32, -Inf32; nan)
    elseif p in (RP.OLE, RP.ULE)
        hi = min(hi, other.hi)
    elseif p in (RP.OGT, RP.UGT)
        other.lo == Inf32 && return fp_range(Inf32, -Inf32; nan)
        lo = max(lo, nextfloat(other.lo))
    elseif p in (RP.OGE, RP.UGE)
        lo = max(lo, other.lo)
    elseif p in (RP.OEQ, RP.UEQ)
        lo, hi, absmin = max(lo, other.lo), min(hi, other.hi), max(absmin, other.absmin)
    elseif p in (RP.ONE, RP.UNE) && other.lo == other.hi
        c = other.lo
        c == 0 && (absmin = max(absmin, nextfloat(0f0)))
        lo == c && isfinite(c) && (lo = nextfloat(lo))
        hi == c && isfinite(c) && (hi = prevfloat(hi))
        lo == c == -Inf32 && (lo = -floatmax(Float32))
        hi == c == Inf32 && (hi = floatmax(Float32))
    end
    if ftz
        # a bound that zero satisfies does not exclude subnormals, which can compare as zero
        largest = prevfloat(floatmin(Float32))
        -floatmin(Float32) < lo <= 0 && (lo = max(r.lo, -largest))
        0 <= hi < floatmin(Float32) && (hi = min(r.hi, largest))
    end
    return fp_range(lo, hi; absmin, nan, r.negzero)
end


## analysis

# what a true or false condition says about `value`, through an operation applied to it
struct RangeFact
    predicate::RP.T
    other::LLVM.Value
    through::Symbol     # :value, :abs, or :difference (`x - x`, which is NaN for Inf and NaN)
    block::LLVM.BasicBlock      # holds in the blocks this one dominates
end

mutable struct FPRangeAnalysis
    ftz::Bool
    ranges::Dict{LLVM.Value,FPRange}
    facts::Dict{LLVM.Value,Vector{RangeFact}}
    domtree::LLVM.DomTree
end

is_f32(v::LLVM.Value) = v.value_type == LLVM.FloatType()

function flushes_subnormals(f::LLVM.Function)
    attributes = f.function_attributes
    for name in ("denormal-fp-math-f32", "denormal-fp-math")
        haskey(attributes, name) || continue
        return !startswith(String(attributes[name].value), "ieee")
    end
    return false
end

"""
    collect_facts!(emit, condition::LLVM.Value, outcome::Bool)

Call `emit(value, predicate, other, through)` for each comparison that must hold when
`condition` has the given outcome.
"""
function collect_facts!(emit, cond::LLVM.Value, outcome::Bool, depth::Int=0)
    depth > 6 && return
    if cond isa LLVM.FCmpInst
        x, y = cond.operands
        is_f32(x) || return
        p = outcome ? cond.predicate : inverse_predicate(cond.predicate)
        fact_about!(emit, x, p, y)
        fact_about!(emit, y, LLVM.swapped_predicate(p), x)
    elseif cond isa LLVM.XorInst && is_true(cond.operands[2])
        collect_facts!(emit, cond.operands[1], !outcome, depth + 1)
    elseif (cond isa LLVM.AndInst && outcome) || (cond isa LLVM.OrInst && !outcome)
        foreach(c -> collect_facts!(emit, c, outcome, depth + 1), collect(cond.operands))
    elseif cond isa LLVM.SelectInst
        c, a, b = cond.operands
        if (outcome && is_false(b)) || (!outcome && is_true(a))
            collect_facts!(emit, c, outcome, depth + 1)
            collect_facts!(emit, outcome ? a : b, outcome, depth + 1)
        end
    end
    return
end

is_true(v) = v isa LLVM.ConstantInt && convert(Bool, v)
is_false(v) = v isa LLVM.ConstantInt && !convert(Bool, v)

function fact_about!(emit, x::LLVM.Value, p::RP.T, y::LLVM.Value)
    x isa LLVM.Constant && return
    emit(x, p, y, :value)
    if x isa LLVM.CallInst && math_function(x) === :fabs
        emit(x.operands[1], p, y, :abs)
    elseif x isa LLVM.FSubInst && x.operands[1] == x.operands[2]
        emit(x.operands[1], p, y, :difference)
    end
    return
end

function apply_fact(r::FPRange, p::RP.T, other::FPRange, through::Symbol, ftz::Bool)
    through === :value && return refine(r, p, other; ftz)
    if through === :abs
        m = refine(range_abs(r), p, other; ftz)
        has_number(m) || return FPRange(Inf32, -Inf32, Inf32, r.nan & m.nan, false)
        return fp_range(max(r.lo, -m.hi), min(r.hi, m.hi); absmin=max(r.absmin, m.lo),
                        nan=r.nan & m.nan, r.negzero)
    end
    # `x - x` is a number only for finite `x`
    refine(FPRange(0f0, 0f0, 0f0, true, false), p, other).nan && return r
    return fp_range(max(r.lo, -floatmax(Float32)), min(r.hi, floatmax(Float32)); r.absmin,
                    r.negzero)
end

# the range of a value at the start of a block, or on the edge to one
function range_at(a::FPRangeAnalysis, v::LLVM.Value, bb::LLVM.BasicBlock)
    v isa LLVM.ConstantFP && return fp_constant(convert(Float32, v))
    v isa LLVM.Instruction || return refine_at(a, FP_ANY, v, bb)
    r = get(a.ranges, v, FP_NONE)
    return refine_at(a, r, v, bb)
end

function refine_at(a::FPRangeAnalysis, r::FPRange, v::LLVM.Value, bb::LLVM.BasicBlock)
    facts = get(a.facts, v, nothing)
    facts === nothing && return r
    for fact in facts
        if fact.block == bb || LLVM.dominates(a.domtree, fact.block, bb)
            r = apply_fact(r, fact.predicate, global_range(a, fact.other), fact.through, a.ftz)
        end
    end
    return r
end

function global_range(a::FPRangeAnalysis, v::LLVM.Value)
    v isa LLVM.ConstantFP && return fp_constant(convert(Float32, v))
    v isa LLVM.Instruction && return get(a.ranges, v, FP_NONE)
    return FP_ANY
end

# refine by the outcome of a condition that need not dominate anything, as for a `select`
function refine_by(a::FPRangeAnalysis, r::FPRange, v::LLVM.Value, cond::LLVM.Value, outcome::Bool)
    result = Ref(r)
    collect_facts!(cond, outcome) do x, p, other, through
        x == v || return
        result[] = apply_fact(result[], p, global_range(a, other), through, a.ftz)
    end
    return result[]
end

# device math functions by what they compute, however they are spelled
const MATH_FUNCTIONS = Dict{String,Symbol}()
for (operation, names) in (
        :fabs => ("llvm.fabs.f32", "llvm.nvvm.fabs.f", "llvm.nvvm.fabs.ftz.f", "__nv_fabsf"),
        :sqrt => ("llvm.sqrt.f32", "llvm.nvvm.sqrt.rn.f", "llvm.nvvm.sqrt.rn.ftz.f", "llvm.nvvm.sqrt.f",
                  "llvm.nvvm.sqrt.approx.f", "llvm.nvvm.sqrt.approx.ftz.f", "__nv_sqrtf"),
        :fma => ("llvm.fma.f32", "llvm.fmuladd.f32", "llvm.nvvm.fma.rn.f", "llvm.nvvm.fma.rn.ftz.f"),
        :mul => ("llvm.nvvm.mul.rn.f", "llvm.nvvm.mul.rn.ftz.f"),
        :add => ("llvm.nvvm.add.rn.f", "llvm.nvvm.add.rn.ftz.f"),
        :div => ("llvm.nvvm.div.full", "llvm.nvvm.div.full.ftz", "llvm.nvvm.div.rn.f",
                 "llvm.nvvm.div.rn.ftz.f", "llvm.nvvm.div.approx.f", "llvm.nvvm.div.approx.ftz.f"),
        :maximum => ("llvm.maximum.f32", "llvm.nvvm.fmax.nan.f", "llvm.nvvm.fmax.ftz.nan.f"),
        :minimum => ("llvm.minimum.f32", "llvm.nvvm.fmin.nan.f", "llvm.nvvm.fmin.ftz.nan.f"),
        :maxnum => ("llvm.maxnum.f32", "llvm.nvvm.fmax.f", "llvm.nvvm.fmax.ftz.f", "__nv_fmaxf"),
        :minnum => ("llvm.minnum.f32", "llvm.nvvm.fmin.f", "llvm.nvvm.fmin.ftz.f", "__nv_fminf"),
        :copysign => ("llvm.copysign.f32", "__nv_copysignf"),
        :round => ("llvm.floor.f32", "llvm.ceil.f32", "llvm.trunc.f32", "llvm.rint.f32",
                   "llvm.nearbyint.f32", "llvm.round.f32", "llvm.roundeven.f32", "llvm.nvvm.floor.f",
                   "llvm.nvvm.ceil.f", "llvm.nvvm.trunc.f", "llvm.nvvm.round.f"),
        :exp => ("llvm.exp.f32", "__nv_expf"), :exp2 => ("llvm.exp2.f32", "__nv_exp2f"),
        :exp10 => ("llvm.exp10.f32", "__nv_exp10f"), :expm1 => ("__nv_expm1f",),
        :log => ("llvm.log.f32", "__nv_logf"), :log2 => ("llvm.log2.f32", "__nv_log2f"),
        :log10 => ("llvm.log10.f32", "__nv_log10f"), :log1p => ("__nv_log1pf",),
        :cbrt => ("__nv_cbrtf",), :pow => ("llvm.pow.f32", "__nv_powf"),
        :sincos => ("llvm.sin.f32", "llvm.cos.f32", "__nv_sinf", "__nv_cosf"),
        :tanh => ("__nv_tanhf",)), name in names
    MATH_FUNCTIONS[name] = operation
end

function math_function(call::LLVM.CallInst)
    f = call.called_operand
    return f isa LLVM.Function ? get(MATH_FUNCTIONS, f.name, nothing) : nothing
end

# some functions flush subnormals wherever they are used, and libdevice's do so internally
function always_flushes(call::LLVM.CallInst)
    name = call.called_operand.name
    return occursin(".ftz.", name) || endswith(name, ".ftz") || startswith(name, "__nv_")
end

function range_call(operation::Symbol, args, same_operand::Bool)
    x = args[1]
    operation === :fabs && return range_abs(x)
    operation === :sqrt && return range_sqrt(x; ulps=3)
    operation === :fma && return range_add(same_operand ? range_square(x) : range_mul(x, args[2]),
                                           args[3]; fused=true)
    operation === :mul && return same_operand ? range_square(x) : range_mul(x, args[2])
    operation === :add && return range_add(x, args[2])
    operation === :div && return range_div(x, args[2])
    operation === :maximum && return range_max(x, args[2]; propagate=true)
    operation === :minimum && return range_min(x, args[2]; propagate=true)
    operation === :maxnum && return range_max(x, args[2]; propagate=false)
    operation === :minnum && return range_min(x, args[2]; propagate=false)
    operation === :copysign && return range_copysign(x, args[2])
    operation === :round && return has_number(x) ?
        fp_range(floor(x.lo), ceil(x.hi); x.nan) : x
    operation === :exp && return positive_result(range_increasing(exp, x, 4, 0f0, Inf32))
    operation === :exp2 && return positive_result(range_increasing(exp2, x, 4, 0f0, Inf32))
    operation === :exp10 && return positive_result(range_increasing(exp10, x, 4, 0f0, Inf32))
    operation === :expm1 && return range_increasing(expm1, x, 4, -1f0, Inf32)
    operation === :log && return range_log(log, x, 4)
    operation === :log2 && return range_log(log2, x, 4)
    operation === :log10 && return range_log(log10, x, 4)
    operation === :cbrt && return range_increasing(cbrt, x, 4, -Inf32, Inf32)
    operation === :pow && return range_pow(x, args[2])
    operation === :sincos && return fp_range(-1f0, 1f0; nan=x.nan | (largest_magnitude(x) == Inf32))
    operation === :tanh && return range_increasing(tanh, x, 4, -1f0, 1f0)
    return FP_ANY
end

positive_result(r::FPRange) = FPRange(r.lo, r.hi, r.absmin, r.nan, false)

function transfer(a::FPRangeAnalysis, inst::LLVM.Instruction, bb::LLVM.BasicBlock)
    ftz = a.ftz
    operand(i) = flushed(range_at(a, inst.operands[i], bb), ftz)
    if inst isa LLVM.PHIInst
        r = FP_NONE
        for (value, from) in inst.incoming
            LLVM.isreachable(a.domtree, from) || continue
            incoming = range_at(a, value, from)
            branch = LLVM.terminator(from)
            if branch isa LLVM.BrInst && LLVM.isconditional(branch)
                taken, other = LLVM.successors(branch)
                taken == other || (incoming = refine_by(a, incoming, value, branch.condition, taken == bb))
            end
            r = union(r, incoming)
        end
        return r
    elseif inst isa LLVM.SelectInst
        cond, x, y = inst.operands
        cond.value_type isa LLVM.VectorType && return FP_ANY
        return union(refine_by(a, range_at(a, x, bb), x, cond, true),
                     refine_by(a, range_at(a, y, bb), y, cond, false))
    elseif inst isa LLVM.FreezeInst
        x = inst.operands[1]
        # freezing a poison value gives an arbitrary one
        return FP_ANY
    end

    r = if inst isa LLVM.FNegInst
        range_neg(range_at(a, inst.operands[1], bb))
    elseif inst isa LLVM.FAddInst
        range_add(operand(1), operand(2); fused=any(is_product_or_negative, inst.operands))
    elseif inst isa LLVM.FSubInst
        x, y = operand(1), operand(2)
        if inst.operands[1] == inst.operands[2]
            FPRange(0f0, 0f0, 0f0, x.nan | (largest_magnitude(x) == Inf32), false)
        else
            range_add(x, range_neg(y); fused=any(is_product_or_negative, inst.operands))
        end
    elseif inst isa LLVM.FMulInst
        inst.operands[1] == inst.operands[2] ? range_square(operand(1)) :
                                               range_mul(operand(1), operand(2))
    elseif inst isa LLVM.FDivInst
        range_div(operand(1), operand(2))
    elseif inst isa LLVM.SIToFPInst || inst isa LLVM.UIToFPInst
        limit = Float32(2.0^inst.operands[1].value_type.width)
        fp_range(inst isa LLVM.UIToFPInst ? 0f0 : -limit, limit; negzero=false)
    elseif inst isa LLVM.CallInst
        operation = math_function(inst)
        operation === nothing && return FP_ANY
        n = length(inst.arguments)
        ftz |= always_flushes(inst)
        args = ntuple(i -> i <= n ? operand(i) : FP_ANY, 3)
        same = n >= 2 && inst.arguments[1] == inst.arguments[2]
        result = range_call(operation, args, same)
        ftz && operation in (:maximum, :minimum, :maxnum, :minnum) ?
            include_unflushed(result, args[1], args[2]) : result
    else
        return FP_ANY
    end
    if LLVM.supports_fast_math(inst)
        flags = inst.fast_math
        # other flags let the back-end compute something that rounds differently
        (flags.reassoc || flags.arcp || flags.afn) && (r = FP_ANY)
        flags.nnan && (r = FPRange(r.lo, r.hi, r.absmin, false, r.negzero))
        flags.nsz && (r = FPRange(r.lo, r.hi, r.absmin, r.nan, has_zero(r)))
        flags.ninf && has_number(r) &&
            (r = fp_range(max(r.lo, -floatmax(Float32)), min(r.hi, floatmax(Float32));
                          r.absmin, r.nan, r.negzero))
    end
    return flushed(r, ftz)
end

without_negation(v::LLVM.Value) = v isa LLVM.FNegInst ? without_negation(v.operands[1]) : v
is_product_or_negative(v::LLVM.Value) = without_negation(v) isa LLVM.FMulInst

# bounds that a value growing in a loop is widened to, so that the analysis ends
const WIDENING_BOUNDS = (0f0, floatmin(Float32), 1f-18, 1f0, 1f18, floatmax(Float32), Inf32)

function widen(old::FPRange, new::FPRange)
    has_number(old) || return new
    has_number(new) || return new
    lo = new.lo >= old.lo ? old.lo :
         new.lo >= 0 ? maximum(b for b in WIDENING_BOUNDS if b <= new.lo) :
                       -minimum(b for b in WIDENING_BOUNDS if b >= -new.lo)
    hi = new.hi <= old.hi ? old.hi :
         new.hi >= 0 ? minimum(b for b in WIDENING_BOUNDS if b >= new.hi) :
                       -maximum(b for b in WIDENING_BOUNDS if b <= -new.hi)
    absmin = new.absmin >= old.absmin ? old.absmin :
             maximum(b for b in WIDENING_BOUNDS if b <= new.absmin)
    return FPRange(lo, hi, absmin, new.nan, new.negzero)
end

"""
    analyze_ranges(f::LLVM.Function, domtree::LLVM.DomTree)

Compute the range of every `float` in `f`. Query the result with `range_at`.
"""
function analyze_ranges(f::LLVM.Function, domtree::LLVM.DomTree;
                        ftz::Bool=flushes_subnormals(f))
    a = FPRangeAnalysis(ftz, Dict{LLVM.Value,FPRange}(), Dict{LLVM.Value,Vector{RangeFact}}(), domtree)
    blocks = [bb for bb in blocks_in_reverse_postorder(f)]
    for bb in blocks
        branch = LLVM.terminator(bb)
        (branch isa LLVM.BrInst && LLVM.isconditional(branch)) || continue
        taken, other = LLVM.successors(branch)
        taken == other && continue
        for (successor, outcome) in ((taken, true), (other, false))
            length(collect(LLVM.predecessors(successor))) == 1 || continue
            collect_facts!(branch.condition, outcome) do x, p, y, through
                push!(get!(Vector{RangeFact}, a.facts, x), RangeFact(p, y, through, successor))
            end
        end
    end

    values = [(inst, bb) for bb in blocks for inst in bb.instructions if is_f32(inst)]
    # grow the ranges until they hold in every block, however often a loop runs
    for sweep in 1:32
        changed = false
        for (inst, bb) in values
            old = get(a.ranges, inst, FP_NONE)
            new = union(old, transfer(a, inst, bb))
            issubset(new, old) && haskey(a.ranges, inst) && continue
            inst isa LLVM.PHIInst && sweep > 2 && (new = widen(old, new))
            a.ranges[inst] = new
            changed = true
        end
        changed || break
        if sweep == 32
            foreach(((inst, _),) -> a.ranges[inst] = FP_ANY, values)
            return a
        end
    end
    # widening overshoots, and evaluating ranges that hold gives ranges that hold
    for _ in 1:2, (inst, bb) in values
        a.ranges[inst] = transfer(a, inst, bb)
    end
    return a
end

function blocks_in_reverse_postorder(f::LLVM.Function)
    order = LLVM.BasicBlock[]
    seen = Set{LLVM.BasicBlock}()
    entry = first(f.blocks)
    stack = [(entry, collect(LLVM.BasicBlock, LLVM.successors(LLVM.terminator(entry))))]
    push!(seen, entry)
    while !isempty(stack)
        bb, remaining = last(stack)
        if isempty(remaining)
            push!(order, bb)
            pop!(stack)
        else
            next = popfirst!(remaining)
            next in seen && continue
            push!(seen, next)
            push!(stack, (next, collect(LLVM.BasicBlock, LLVM.successors(LLVM.terminator(next)))))
        end
    end
    return reverse!(order)
end


## integer views of a float

"""
    bits_range(a::FPRangeAnalysis, v::LLVM.Value, bb::LLVM.BasicBlock)

Return the smallest and largest unsigned value of an `i32` computed from the bits of a float, or
`nothing`. The bits of numbers that are not negative are in the same order as the numbers.
"""
function bits_range(a::FPRangeAnalysis, v::LLVM.Value, bb::LLVM.BasicBlock, depth::Int=0)
    (depth > 4 || v.value_type != LLVM.Int32Type()) && return nothing
    if v isa LLVM.ConstantInt
        c = convert(UInt32, v)
        return (c, c)
    elseif v isa LLVM.BitCastInst && is_f32(v.operands[1])
        r = range_at(a, v.operands[1], bb)
        (has_number(r) && r.lo >= 0 && !r.negzero && !r.nan) || return nothing
        return (reinterpret(UInt32, r.lo + 0f0), reinterpret(UInt32, r.hi + 0f0))
    elseif v isa LLVM.LShrInst || v isa LLVM.AndInst
        c = v.operands[2]
        c isa LLVM.ConstantInt || return nothing
        r = bits_range(a, v.operands[1], bb, depth + 1)
        r === nothing && return nothing
        n = convert(UInt32, c)
        v isa LLVM.LShrInst && return n < 32 ? (r[1] >> n, r[2] >> n) : nothing
        # keeping all bits from some position up keeps the order
        count_ones(~(n | 0x80000000) + 0x1) <= 1 && r[2] < 0x80000000 && return (r[1] & n, r[2] & n)
        return (0x00000000, n)
    end
    return nothing
end

function decide_bits(a::FPRangeAnalysis, cmp::LLVM.ICmpInst, bb::LLVM.BasicBlock)
    x, y = cmp.operands
    (x isa LLVM.ConstantInt && y isa LLVM.ConstantInt) && return nothing
    rx = bits_range(a, x, bb)
    rx === nothing && return nothing
    ry = bits_range(a, y, bb)
    ry === nothing && return nothing
    p = cmp.predicate
    if LLVM.is_signed_predicate(p)
        # signed and unsigned order agree while the sign bit is constant
        (rx[1] ⊻ rx[2] | ry[1] ⊻ ry[2]) & 0x80000000 == 0 || return nothing
        rx, ry = map(b -> b ⊻ 0x80000000, rx), map(b -> b ⊻ 0x80000000, ry)
    end
    if p in (IP.EQ, IP.NE)
        rx[1] == rx[2] == ry[1] == ry[2] && return p == IP.EQ
        (rx[2] < ry[1] || ry[2] < rx[1]) && return p == IP.NE
    elseif p in (IP.ULT, IP.SLT)
        rx[2] < ry[1] && return true
        rx[1] >= ry[2] && return false
    elseif p in (IP.ULE, IP.SLE)
        rx[2] <= ry[1] && return true
        rx[1] > ry[2] && return false
    elseif p in (IP.UGT, IP.SGT)
        rx[1] > ry[2] && return true
        rx[2] <= ry[1] && return false
    elseif p in (IP.UGE, IP.SGE)
        rx[1] >= ry[2] && return true
        rx[2] < ry[1] && return false
    end
    return nothing
end


## simplification

"""
    fold_ranges!(f::LLVM.Function, domtree; ftz, exact=true)

Remove comparisons, `min`, `max` and `abs` that have no effect for any value their operands can
have, and return how many. No result changes, not even in the sign of a zero. With `exact`, a
guard also stays if it separates a product from a sum, as the back-end would otherwise fuse
these, which rounds differently.
"""
function fold_ranges!(f::LLVM.Function, domtree::LLVM.DomTree; exact::Bool=true, kwargs...)
    a = analyze_ranges(f, domtree; kwargs...)
    replacements = Dict{LLVM.Value,LLVM.Value}()
    for bb in f.blocks
        LLVM.isreachable(domtree, bb) || continue
        for inst in bb.instructions
            new = simplified(a, inst, bb)
            new === nothing || (replacements[inst] = new)
        end
    end
    exact && keep_separations!(replacements, f)
    for (inst, new) in replacements
        # the operand that remains can be replaced too
        while haskey(replacements, new)
            new = replacements[new]
        end
        replace_uses!(inst, new)
    end
    foreach(erase!, keys(replacements))
    return length(replacements)
end

function simplified(a::FPRangeAnalysis, inst::LLVM.Instruction, bb::LLVM.BasicBlock)
    if inst isa LLVM.FCmpInst && is_f32(inst.operands[1])
        x, y = (flushed(range_at(a, v, bb), a.ftz) for v in inst.operands)
        result = decide(inst.predicate, x, y)
        return result === nothing ? nothing : ConstantInt(LLVM.Int1Type(), result)
    elseif inst isa LLVM.ICmpInst
        result = decide_bits(a, inst, bb)
        return result === nothing ? nothing : ConstantInt(LLVM.Int1Type(), result)
    elseif inst isa LLVM.CallInst && is_f32(inst)
        operation = math_function(inst)
        # flushing a subnormal operand is an effect too
        ftz = a.ftz || (operation !== nothing && always_flushes(inst))
        intact(r) = !ftz || r.absmin >= floatmin(Float32) || r.lo == 0 == r.hi
        if operation === :fabs
            x = range_at(a, inst.operands[1], bb)
            unchanged = has_number(x) && x.lo >= 0 && !x.negzero && !x.nan && intact(x)
            return unchanged ? inst.operands[1] : nothing
        elseif operation in (:maximum, :maxnum, :minimum, :minnum)
            x, y = range_at(a, inst.operands[1], bb), range_at(a, inst.operands[2], bb)
            (x.nan || y.nan || !has_number(x) || !has_number(y)) && return nothing
            smaller = operation in (:minimum, :minnum)
            wins(p, q) = intact(p) && (smaller ? p.hi < q.lo : p.lo > q.hi)
            # equal values are only interchangeable if neither is a zero with another sign
            ties(p, q) = intact(p) && p.lo >= 0 && q.lo >= 0 && !p.negzero && !q.negzero &&
                         (smaller ? p.hi <= q.lo : p.lo >= q.hi)
            (wins(x, y) || ties(x, y)) && return inst.operands[1]
            (wins(y, x) || ties(y, x)) && return inst.operands[2]
        end
    end
    return nothing
end

# drop the replacements after which a sum would directly use a product that it did not before
function keep_separations!(replacements::Dict{LLVM.Value,LLVM.Value}, f::LLVM.Function)
    while !isempty(replacements)
        edges, folded = remaining_edges(f, replacements)
        causes = Set{LLVM.Value}()
        for bb in f.blocks, inst in bb.instructions
            (inst isa LLVM.FAddInst || inst isa LLVM.FSubInst) && is_f32(inst) || continue
            for x in inst.operands
                is_product_or_negative(x) && continue
                used = Set{LLVM.Value}()
                becomes = without_replaced(x, replacements, edges, folded, used)
                becomes isa LLVM.FMulInst && union!(causes, used)
            end
        end
        isempty(causes) && return
        foreach(c -> delete!(replacements, c), causes)
    end
    return
end

# the value `v` has once the replacements are made and dead branches are gone, up to its sign.
# `used` collects the replacements responsible for that.
function without_replaced(v::LLVM.Value, replacements, edges, folded, used)
    for _ in 1:32
        if v isa LLVM.FNegInst
            v = v.operands[1]
        elseif haskey(replacements, v)
            push!(used, v)
            v = replacements[v]
        elseif v isa LLVM.SelectInst
            outcome = known_outcome(v.operands[1], replacements, used)
            outcome === nothing && return v
            v = v.operands[outcome ? 2 : 3]
        elseif v isa LLVM.PHIInst && !isempty(folded)
            bb = LLVM.parent(v)
            incoming = unique(x for (x, from) in v.incoming if (from, bb) in edges && x != v)
            length(incoming) == 1 || return v
            union!(used, folded)
            v = only(incoming)
        else
            return v
        end
    end
    return v
end

# the value of a condition if the replacements decide it
function known_outcome(cond::LLVM.Value, replacements, used, depth::Int=0)
    if haskey(replacements, cond)
        push!(used, cond)
        cond = replacements[cond]
    end
    cond isa LLVM.ConstantInt && return convert(Bool, cond)
    depth > 6 && return nothing
    recurse(c) = known_outcome(c, replacements, used, depth + 1)
    if cond isa LLVM.AndInst || cond isa LLVM.OrInst
        x, y = map(recurse, collect(cond.operands))
        absorbing = cond isa LLVM.OrInst
        (x === absorbing || y === absorbing) && return absorbing
        return x === nothing || y === nothing ? nothing : !absorbing
    elseif cond isa LLVM.XorInst
        x, y = map(recurse, collect(cond.operands))
        return x === nothing || y === nothing ? nothing : x ⊻ y
    elseif cond isa LLVM.SelectInst
        c, x, y = map(recurse, collect(cond.operands))
        c === nothing && return x === y ? x : nothing
        return c ? x : y
    end
    return nothing
end

# the edges of the control flow that are left, and the replacements that decide a branch
function remaining_edges(f::LLVM.Function, replacements)
    edges = Set{Tuple{LLVM.BasicBlock,LLVM.BasicBlock}}()
    folded = Set{LLVM.Value}()
    seen = Set{LLVM.BasicBlock}([first(f.blocks)])
    worklist = collect(seen)
    while !isempty(worklist)
        bb = pop!(worklist)
        branch = LLVM.terminator(bb)
        successors = collect(LLVM.BasicBlock, LLVM.successors(branch))
        if branch isa LLVM.BrInst && LLVM.isconditional(branch)
            used = Set{LLVM.Value}()
            outcome = known_outcome(branch.condition, replacements, used)
            if outcome !== nothing
                union!(folded, used)
                successors = successors[outcome ? (1:1) : (2:2)]
            end
        end
        for next in successors
            push!(edges, (bb, next))
            next in seen && continue
            push!(seen, next)
            push!(worklist, next)
        end
    end
    return edges, folded
end


## pass

folds_ranges(target::AbstractCompilerTarget) = false
folds_ranges(target::PTXCompilerTarget) =
    is_enabled(target, "F54") && is_enabled(target, "F54fold")

# may the back-end fuse a product into a sum that the IR does not mark as contractable?
fuses_products(target::AbstractCompilerTarget) = false
fuses_products(target::PTXCompilerTarget) = target.fma_contraction

# a guard that is gone leaves behind the branch or `select` it decided, and dead arguments
function fold_ranges!(job, f::LLVM.Function, am::LLVM.FunctionAnalysisManager)
    changed = fold_ranges!(f, am[LLVM.DomTree]; exact=fuses_products(job.config.target))
    changed == 0 && return PreservedAnalyses(AllAnalyses)
    LLVM.invalidate!(am, PreservedAnalyses(CFGAnalyses))
    @dispose pb=PassBuilder() begin
        add!(pb, simplifycfg_pass(job, BasicSimplifyCFGOptions))
        add!(pb, instcombine_pass(job))
        run!(pb, f, am)
    end
    return PreservedAnalyses()
end
FPRangeFoldPass(job) =
    FunctionPass("GPUFPRangeFold", (f, am) -> fold_ranges!(job, f, am); analyses=true)
