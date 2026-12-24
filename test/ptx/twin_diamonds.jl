# `merge_twin_predicate_diamonds!` moves the second of two `if`s with the same condition up to the first one. It may only do
# that if the way between them leads nowhere else, and into no loop: there the second `if` runs in each round, and what it
# loads can change. Every function here runs on the processor, before and after the step.

using GPUCompiler.DualScalarSLP: merge_twin_predicate_diamonds!
using Random: Xoshiro

# The number of merges, and the function afterwards
function merge_twins(ir)
    Context() do _
        mod = parse(LLVM.Module, ir)
        verify(mod)
        merges = merge_twin_predicate_diamonds!(mod.functions["f"])
        verify(mod)
        return merges, string(mod)
    end
end

# What it returns and leaves in four cells of memory, for all values of its two conditions
function results(ir)
    f = @eval (a, b, p) -> Base.llvmcall(($ir, "f"), Float32, Tuple{UInt8, UInt8, UInt64}, a, b, p)
    return map(Iterators.product((0x00, 0x01), (0x00, 0x01))) do (a, b)
        cells = Float32[1, -0.5, 2, 0.75]
        returned = GC.@preserve cells Base.invokelatest(f, a, b, UInt64(UInt(pointer(cells))))
        return [returned; cells]
    end
end

const HEAD = """
    define float @f(i8 %a8, i8 %b8, i64 %p64) {
    entry:
      %a = trunc i8 %a8 to i1
      %b = trunc i8 %b8 to i1
      %p = inttoptr i64 %p64 to float*
    """

# An `if` that loads the first cell, and then a loop of three rounds that starts with `if (%c)` and stores to that cell
loop_behind_an_if(c) = HEAD * """
      br i1 %a, label %s1, label %m1
    s1:
      %v1 = fadd float 1.0, 2.0
      br label %m1
    m1:
      %start = phi float [ %v1, %s1 ], [ 0.0, %entry ]
      br label %head
    head:
      %k = phi i64 [ 0, %m1 ], [ %next, %latch ]
      %c = phi i1 [ %a, %m1 ], [ %b, %latch ]
      %sum = phi float [ %start, %m1 ], [ %new, %latch ]
      br i1 $c, label %s2, label %m2
    s2:
      %x = load float, float* %p, align 4
      br label %m2
    m2:
      %y = phi float [ %x, %s2 ], [ 0.0, %head ]
      %new = fadd float %sum, %y
      store float %new, float* %p, align 4
      %next = add i64 %k, 1
      %more = icmp slt i64 %next, 3
      br i1 %more, label %latch, label %exit
    latch:
      br label %head
    exit:
      ret float %new
    }
    """

@testset "an if at the start of a loop stays there" begin
    ir = loop_behind_an_if("%a")
    merges, after = merge_twins(ir)
    @test merges == 0
    @test first.(results(ir)) == first.(results(after)) == [0 0; 16 16]
    # a condition that each round chooses
    ir = loop_behind_an_if("%c")
    merges, after = merge_twins(ir)
    @test merges == 0
    @test results(ir) == results(after)
end

@testset "a way with another way in" begin
    ir = HEAD * """
          br i1 %b, label %first, label %other
        first:
          br i1 %a, label %s1, label %m1
        s1:
          %v1 = load float, float* %p, align 4
          br label %m1
        m1:
          %u = phi float [ %v1, %s1 ], [ 0.0, %first ]
          br label %next
        other:
          br label %next
        next:
          br i1 %a, label %s2, label %m2
        s2:
          %q = getelementptr float, float* %p, i64 2
          %x = load float, float* %q, align 4
          br label %m2
        m2:
          %y = phi float [ %x, %s2 ], [ 5.0, %next ]
          ret float %y
        }
        """
    merges, after = merge_twins(ir)
    @test merges == 0
    @test results(ir) == results(after)
end

@testset "two ifs in a row are still merged" begin
    ir = HEAD * """
          br i1 %a, label %s1, label %m1
        s1:
          %v1 = load float, float* %p, align 4
          br label %m1
        m1:
          %u = phi float [ %v1, %s1 ], [ 0.0, %entry ]
          br label %next
        next:
          br i1 %a, label %s2, label %m2
        s2:
          %q = getelementptr float, float* %p, i64 2
          %x = load float, float* %q, align 4
          br label %m2
        m2:
          %y = phi float [ %x, %s2 ], [ 5.0, %next ]
          %z = fadd float %u, %y
          ret float %z
        }
        """
    merges, after = merge_twins(ir)
    @test merges == 1
    @test count("br i1", after) == 1
    @test results(ir) == results(after)
end

#
# Random functions: nested loops, `if`s with repeated conditions or with one that the round decides, blocks with two ways in,
# loads and stores. Often with the shape that is dangerous, the same condition in front of a loop and at its start
#

mutable struct Writer
    io::IOBuffer
    names::Int
    block::String
    rng::Xoshiro
end
new_name(w, what="v") = "$what$(w.names += 1)"
emit(w, text) = println(w.io, "  ", text)
value(w, text) = (name = "%" * new_name(w); emit(w, "$name = $text"); name)
start(w, label) = (println(w.io, label, ":"); w.block = label)
chance(w, p) = rand(w.rng) < p

# one of the four cells, in a loop also one that depends on the round
address(w, round) = value(w, "getelementptr float, float* %p, i64 " *
                             (round !== nothing && chance(w, 0.4) ? value(w, "and i64 $round, 3") : string(rand(w.rng, 0:3))))
load(w, round) = value(w, "load float, float* $(address(w, round)), align 4")
store(w, floats, round) = emit(w, "store float $(rand(w.rng, floats)), float* $(address(w, round)), align 4")
compute(w, floats) = value(w, "f$(rand(w.rng, ("add", "mul", "sub"))) float $(rand(w.rng, floats)), $(rand(w.rng, floats))")

# `known`: the values that the `if` can use. For a dangerous one, those from outside of the loop
function skip_diamond(w, floats, condition, round; known=floats)
    side, merge, header = new_name(w, "side"), new_name(w, "merge"), w.block
    emit(w, chance(w, 0.2) ? "br i1 $condition, label %$merge, label %$side" : "br i1 $condition, label %$side, label %$merge")
    start(w, side)
    inner = copy(known)
    for _ in 1:rand(w.rng, 1:3)
        push!(inner, chance(w, 0.5) ? load(w, round) : compute(w, inner))
    end
    chance(w, 0.15) && store(w, inner, round)
    emit(w, "br label %$merge")
    start(w, merge)
    push!(floats, value(w, "phi float [ $(last(inner)), %$side ], [ $(rand(w.rng, known)), %$header ]"))
end

function two_ways(w, floats, condition)
    one, two, merge = new_name(w, "one"), new_name(w, "two"), new_name(w, "merge")
    emit(w, "br i1 $condition, label %$one, label %$two")
    values = map((one, two)) do label
        start(w, label)
        x = compute(w, floats)
        emit(w, "br label %$merge")
        return x
    end
    start(w, merge)
    push!(floats, value(w, "phi float [ $(values[1]), %$one ], [ $(values[2]), %$two ]"))
end

function rounds(w, floats, conditions, depth)
    twin = chance(w, 0.5) ? rand(w.rng, conditions) : nothing
    twin === nothing || skip_diamond(w, floats, twin, nothing)
    outside, before = copy(floats), w.block
    head, latch, out = new_name(w, "head"), new_name(w, "latch"), new_name(w, "out")
    next, sum = "%" * new_name(w), "%" * new_name(w)
    emit(w, "br label %$head")
    start(w, head)
    round = value(w, "phi i64 [ 0, %$before ], [ $next, %$latch ]")
    inner = [floats; value(w, "phi float [ $(rand(w.rng, floats)), %$before ], [ $sum, %$latch ]")]
    if twin !== nothing
        skip_diamond(w, inner, twin, nothing; known=outside)
        chance(w, 0.6) && store(w, inner, nothing)
    end
    found = last(inner)
    inside = chance(w, 0.3) ? [conditions; value(w, "icmp eq i64 $round, $(rand(w.rng, 0:2))")] : conditions
    statements(w, inner, inside, round, depth + 1, rand(w.rng, 1:4))
    half = value(w, "fmul float $(last(inner)), 5.000000e-01")
    emit(w, "$sum = fadd float $half, $found")
    emit(w, "$next = add i64 $round, 1")
    emit(w, "br i1 $(value(w, "icmp slt i64 $next, $(rand(w.rng, 1:3))")), label %$latch, label %$out")
    start(w, latch)
    emit(w, "br label %$head")
    start(w, out)
    push!(floats, sum)
end

function statements(w, floats, conditions, round, depth, count)
    for _ in 1:count
        kind = rand(w.rng)
        if kind < 0.45
            skip_diamond(w, floats, rand(w.rng, conditions), round)
        elseif kind < 0.6 && depth < 3
            rounds(w, floats, conditions, depth)
        elseif kind < 0.7
            two_ways(w, floats, rand(w.rng, conditions))
        elseif kind < 0.8
            store(w, floats, round)
        elseif kind < 0.9
            label = new_name(w, "next")
            emit(w, "br label %$label")
            start(w, label)
        else
            push!(floats, load(w, round))
        end
    end
end

function random_function(seed)
    w = Writer(IOBuffer(), 0, "entry", Xoshiro(seed))
    print(w.io, HEAD)
    floats = [value(w, "load float, float* %p, align 4"), "1.500000e+00"]
    statements(w, floats, ["%a", "%a", "%b"], nothing, 0, 6)
    store(w, floats, nothing)
    emit(w, "ret float $(foldl((x, y) -> value(w, "fadd float $x, $y"), floats))")
    println(w.io, "}")
    return String(take!(w.io))
end

@testset "random functions with loops" begin
    changed = wrong = 0
    for seed in 1:300
        ir = random_function(seed)
        merges, after = merge_twins(ir)
        merges == 0 && continue
        changed += 1
        wrong += !isequal(results(ir), results(after))
    end
    @test changed > 30
    @test wrong == 0
end
