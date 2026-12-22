using GPUCompiler: split_minmax!

@testset "min and max that propagate NaN" begin
    split(ir, types=(Float32, Float64)) = transform_function(f -> split_minmax!(LLVM.parent(f), types), ir)
    call(name, T, x, y) = """
        define $T @f($T %x, $T %y) {
          %r = call $T @$name($T $x, $T $y)
          ret $T %r
        }
        declare $T @$name($T, $T)"""
    for (T, bits) in (("float", 32), ("double", 64))
        n, ir = split(call("llvm.maximum.f$bits", T, "%x", "%y"))
        @test n == 1
        @test occursin("fcmp uno $T %x, %y", ir)
        @test occursin("call $T @llvm.maxnum.f$bits($T %x, $T %y)", ir)
        @test !occursin("call $T @llvm.maximum", ir)

        # a constant needs a comparison only, on either side
        for (name, compare, c) in (("maximum", "ugt", "0.0"), ("maximum", "ugt", "1.0"), ("minimum", "ult", "1.0"), ("minimum", "ult", "-0.0")),
            operands in (("%x", c), (c, "%x"))
            n, ir = split(call("llvm.$name.f$bits", T, operands...))
            @test n == 1
            @test occursin("fcmp $compare $T %x, ", ir)
            @test !occursin("num.f$bits", ir)
        end
        # the comparison finds both zeros equal, and would return the wrong one here
        for (name, c) in (("maximum", "-0.0"), ("minimum", "0.0"))
            n, ir = split(call("llvm.$name.f$bits", T, "%x", c))
            @test n == 1
            @test occursin("@llvm.$(name[1:3])num.f$bits($T %x", ir)
        end
    end
    @test first(split(call("llvm.maximum.f32", "float", "%x", "%y"), (Float64,))) == 0
end
