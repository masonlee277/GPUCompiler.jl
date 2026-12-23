# A kernel with parts that divide in different ways computes in each of them what a kernel of that part
# alone does. The code has no branches, so each number that it stores is one expression of its arguments.
@testset "accuracy of the parts of a kernel" begin
    options = (exact     = (;),
               full      = (; prec_div=1),
               fast      = (; prec_div=0),
               fast_all  = (; prec_div=0, math_diet=:sfu_diet_keep_pow),
               corrected = (; shared_recip=:rcp_2nr_markstein_all))
    math_of(; prec_div=2, math_diet=:none, shared_recip=:none) =
        GPUCompiler.MathOptions(prec_div, math_diet, shared_recip)
    names = map(o -> Symbol(math_of(; o...)), options)

    backends = GPUCompiler._find_llvmgpu_path() === nothing ? (:nvptx, :nvvm) : (:nvptx, :nvvm, :llvmgpu)

    mod = @eval module $(gensym())
        using GPUCompiler: with_math
        using Core.Intrinsics: sqrt_llvm
        store!(out, x, n) = Base.pointerset(out, x, n, 4)
        # each division is one of the same numbers as in all other parts
        @inline function numbers(out, n, a, b, c, d)
            store!(out, a / b, n + 1)
            store!(out, 1 / sqrt_llvm(c), n + 2)
            store!(out, sqrt_llvm(a) + c / b, n + 3)
            store!(out, c / 4, n + 4)                     # LLVM makes a product of this,
            store!(out, 1f0 / (d ? 3f0 : 3f0), n + 5)     # and computes this
            store!(out, @fastmath(a / c), n + 6)
            return
        end
        alone(out, a, b, c, d) = numbers(out, 0, a, b, c, d)
        function joined(out, a, b, c, d, first, second)
            numbers(out, 0, a, b, c, d)
            with_math(numbers, first, out, 6, a, b, c, d)
            with_math(numbers, second, out, 12, a, b, c, d)
        end
        # the second part is called by the first one, and keeps its own accuracy
        @inline function outer(out, n, a, b, c, d, second)
            numbers(out, n, a, b, c, d)
            with_math(numbers, second, out, n + 6, a, b, c, d)
        end
        function nested(out, a, b, c, d, first, second)
            numbers(out, 0, a, b, c, d)
            with_math(outer, first, out, 6, a, b, c, d, second)
        end

        # a function that both parts call, and that stays one
        @noinline ratio(a, b) = a / b
        called(out, a, b) = store!(out, ratio(a, b), 1)
        function calling(out, a, b, name)
            store!(out, ratio(a, b), 2)
            with_math(called, name, out, a, b)
            return
        end
    end

    # the numbers that a kernel stores, in the order of their addresses
    function stored(kernel, types...; kwargs...)
        ptx = sprint(io -> PTX.code_native(io, kernel, Tuple{Ptr{Float32},Float32,Float32,Float32,Bool,types...};
                                           cap=v"9.0", ptx=v"8.0", kernel=true, kwargs...))
        values, found = Dict{SubString,String}(), Dict{Int,String}()
        value(x) = replace(x, r"%\w+" => name -> values[name], r"\[\w+_param_(\d)\]" => s"\1")
        for m in eachmatch(r"^\s*([a-z][\w.]*)\s+([^;\n]*);"m, ptx)
            op, operands = m[1], split(m[2], r"\s*,\s*")
            if startswith(op, "st.")
                offset = match(r"\+(\d+)\]", operands[1])
                found[offset === nothing ? 0 : parse(Int, offset[1])] = value(operands[2])
            elseif length(operands) > 1
                numbers = value.(operands[2:end])
                op in ("add.rn.f32", "mul.rn.f32", "fma.rn.f32") && sort!(view(numbers, 1:2))
                # (libNVVM takes `rcp.approx` for `div.full` of 1, which has the same bits)
                op == "div.full.f32" && occursin("0f3F800000", numbers[1]) && (op = "rcp.approx.f32"; popfirst!(numbers))
                values[operands[1]] = "$op($(join(numbers, ", ")))"
            end
        end
        return [found[at] for at in sort!(collect(keys(found)))]
    end

    @testset "$backend, $whole" for backend in backends, whole in keys(options)
        alone = map(o -> stored(mod.alone; backend, o...), options)
        @test all(==(6), map(length, alone))
        for first in keys(options), second in keys(options)
            pair = (Val{names[first]}, Val{names[second]})
            expected = [alone[whole]; alone[first]; alone[second]]
            for kernel in (mod.joined, mod.nested)
                found = stored(kernel, pair...; backend, options[whole]...)
                @test [found[n] => expected[n] for n in eachindex(found, expected) if found[n] != expected[n]] == []
            end
        end
    end

    # two copies of a function, one for each accuracy
    for (name, division) in ((names.fast, "div.approx.f32"), (names.corrected, "rcp.approx.f32"))
        ptx = sprint(io -> PTX.code_native(io, mod.calling, Tuple{Ptr{Float32},Float32,Float32,Val{name}};
                                           cap=v"9.0", ptx=v"8.0", kernel=true, dump_module=true))
        @test count("div.rn.f32", ptx) == count(division, ptx) == 1
    end
end
