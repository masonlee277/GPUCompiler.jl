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
        using GPUCompiler: with_math, with_accuracy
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

        # calculations that name their accuracy, in a kernel that also divides outside of them
        function named(out, a, b, c, d, first, second)
            numbers(out, 0, a, b, c, d)
            with_accuracy(numbers, first, out, 6, a, b, c, d)
            with_accuracy(numbers, second, out, 12, a, b, c, d)
        end
        @inline function outer_named(out, n, a, b, c, d, second)
            numbers(out, n, a, b, c, d)
            with_accuracy(numbers, second, out, n + 6, a, b, c, d)
        end
        function nested_named(out, a, b, c, d, first, second)
            numbers(out, 0, a, b, c, d)
            with_accuracy(outer_named, first, out, 6, a, b, c, d, second)
        end
        all_named(out, a, b, c, d, name) = with_accuracy(numbers, name, out, 0, a, b, c, d)
        # branches and a loop, inside of a calculation and around it
        @inline function some_of(out, n, a, b, c, d)
            d || return nothing
            for i in 1:n
                numbers(out, 6i, a, b, c, i > 3)
            end
            return nothing
        end
        function in_branches(out, n, a, b, c, d, name)
            for i in 1:n
                if i > 2
                    with_accuracy(some_of, name, out, i, a, b, c, d)
                else
                    store!(out, a / b, i)
                end
            end
            return
        end
        unnamed(out, a, b) = (store!(out, a / b, 1); return)
        # a part of a joined kernel that names an accuracy itself
        @inline inner(out, a, b, name) = with_accuracy(called, name, out, a, b)
        part_with_name(out, a, b, part, name) = (store!(out, a / b, 2); with_math(inner, part, out, b, a, name); return)
        # a calculation that can end with an error, and an exact division behind it
        @inline checked(out, a, b) = (a > 0 || throw(DomainError(a)); store!(out, a / b, 1))
        behind_an_error(out, a, b, name) = (with_accuracy(checked, name, out, a, b); store!(out, b / a, 2); return)
        calling_named(out, a, b, name) = (store!(out, ratio(a, b), 2); with_accuracy(called, name, out, a, b); return)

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

    # calculations that name their accuracy have it, and all else in the kernel is exact, whatever its options are
    accuracies = Tuple(name => math_of(; o...) for (name, o) in pairs(options))
    @testset "named, $backend, $whole" for backend in backends, whole in keys(options)
        alone = map(o -> stored(mod.alone; backend, o...), options)
        for first in keys(options), second in keys(options), kernel in (mod.named, mod.nested_named)
            types = (Val{first}, Val{second})
            found, expected = stored(kernel, types...; backend, options[whole]..., accuracies), [alone.exact; alone[first]; alone[second]]
            @test [found[n] => expected[n] for n in eachindex(found, expected) if found[n] != expected[n]] == []
            # `()`: the caller says how accurate the whole kernel is
            @test stored(kernel, types...; backend, options[whole]..., accuracies=()) == repeat(alone[whole], 3)
        end
    end

    @testset "a kernel that is one calculation, $backend, $name" for backend in backends, name in keys(options)
        code(kernel, types...; accuracies=accuracies) = replace(sprint(io -> PTX.code_native(io, kernel, Tuple{Ptr{Float32},Float32,Float32,Float32,Bool,types...}; cap=v"9.0", ptx=v"8.0", kernel=true, backend, options[name]..., accuracies)),
                                         r"\w*(alone|all_named)\w*" => "kernel")
        @test code(mod.all_named, Val{name}) == code(mod.alone; accuracies=())
    end

    @testset "in branches, $backend" for backend in backends
        code(; o...) = sprint(io -> PTX.code_native(io, mod.in_branches, Tuple{Ptr{Float32},Int,Float32,Float32,Float32,Bool,Val{:fast}}; cap=v"9.0", ptx=v"8.0", kernel=true, backend, o...))
        exact, both, fast = code(; accuracies=()), code(; options.fast..., accuracies), code(; options.fast..., accuracies=())
        divisions(ptx) = (count("div.rn.f32", ptx), count("approx", ptx) > 0)
        @test divisions(exact)[1] > divisions(both)[1] == 1 && divisions(both)[2]
        @test divisions(fast) == (0, true)
    end

    # A kernel has no calculation (any more) that names its accuracy, but gets the options of one that had: it is exact
    for backend in backends
        ptx = sprint(io -> PTX.code_native(io, mod.unnamed, Tuple{Ptr{Float32},Float32,Float32}; cap=v"9.0", ptx=v"8.0", kernel=true, backend, options.fast..., accuracies))
        @test occursin("div.rn.f32", ptx) && !occursin("approx", ptx)
    end
    # `()`: a name says nothing. In a part of a joined kernel, that isn't the accuracy of the whole kernel
    for backend in backends
        ptx = sprint(io -> PTX.code_native(io, mod.part_with_name, Tuple{Ptr{Float32},Float32,Float32,Val{names.corrected},Val{:corrected}};
                                           cap=v"9.0", ptx=v"8.0", kernel=true, dump_module=true, backend, options.fast..., accuracies=()))
        @test count("div.approx.f32", ptx) == count("rcp.approx.f32", ptx) == 1
        # where the options are those of another kernel, this part would have other bits than alone
        @test_throws GPUCompiler.AccuraciesNeeded PTX.code_native(devnull, mod.part_with_name, Tuple{Ptr{Float32},Float32,Float32,Val{names.exact},Val{:corrected}};
                                                                  cap=v"9.0", ptx=v"8.0", kernel=true, dump_module=true, backend, options.fast..., accuracies=())
    end
    # what is behind a calculation is exact, also if an error can end it
    for backend in backends
        ptx = sprint(io -> PTX.code_native(io, mod.behind_an_error, Tuple{Ptr{Float32},Float32,Float32,Val{:fast}}; cap=v"9.0", ptx=v"8.0", kernel=true, backend, options.fast..., accuracies))
        @test count("div.rn.f32", ptx) == count("div.approx.f32", ptx) == 1
    end
    # a name that wasn't there when somebody said what the names are
    @test_throws GPUCompiler.AccuraciesNeeded PTX.code_native(devnull, mod.calling_named, Tuple{Ptr{Float32},Float32,Float32,Val{:corrected}}; cap=v"9.0", ptx=v"8.0", kernel=true,
                                                              options.fast..., accuracies=(:fast => math_of(prec_div=0),))

    # nobody has said what the names are
    needed = try
        PTX.code_native(devnull, mod.named, Tuple{Ptr{Float32},Float32,Float32,Float32,Bool,Val{:fast},Val{:full}}; cap=v"9.0", ptx=v"8.0", kernel=true)
    catch err
        err
    end
    @test needed isa GPUCompiler.AccuraciesNeeded && needed.names == [:fast, :full] && !needed.shared_memory

    # two copies of a function, one for each accuracy
    for (name, division) in ((names.fast, "div.approx.f32"), (names.corrected, "rcp.approx.f32"))
        ptx = sprint(io -> PTX.code_native(io, mod.calling, Tuple{Ptr{Float32},Float32,Float32,Val{name}};
                                           cap=v"9.0", ptx=v"8.0", kernel=true, dump_module=true))
        @test count("div.rn.f32", ptx) == count(division, ptx) == 1
    end
    for (name, division) in ((:fast, "div.approx.f32"), (:corrected, "rcp.approx.f32"))
        ptx = sprint(io -> PTX.code_native(io, mod.calling_named, Tuple{Ptr{Float32},Float32,Float32,Val{name}};
                                           cap=v"9.0", ptx=v"8.0", kernel=true, dump_module=true, accuracies))
        @test count("div.rn.f32", ptx) == count(division, ptx) == 1
    end
end
