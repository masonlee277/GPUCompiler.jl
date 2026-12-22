using GPUCompiler: FPRange, analyze_ranges, range_at

@testset "floating-point ranges" begin
    # the range of the value that a function returns, where it returns it
    returned(ir) = @dispose ctx=Context() mod=parse(LLVM.Module, ir) begin
        f = mod.functions["f"]
        DomTree(f) do tree
            bb = last(collect(f.blocks))
            range_at(analyze_ranges(f, tree), only(LLVM.terminator(bb).operands), bb)
        end
    end
    maximum(name, x) = """
        define float @f(float %x) {
          $x
          %y = call float @llvm.$name.f32(float %a, float 1.0)
          ret float %y
        }
        declare float @llvm.$name.f32(float, float)
        declare float @llvm.sqrt.f32(float)"""

    # a loaded value can be anything
    r = returned("""
        define float @f(float* %p) {
          %x = load float, float* %p
          ret float %x
        }""")
    @test r.nan && r.lo == -Inf32 && r.hi == Inf32

    # NaN passes through `maximum`, but not through `maxnum`
    r = returned(maximum("maximum", "%a = fadd float %x, 1.0"))
    @test r.nan && r.lo == 1
    r = returned(maximum("maxnum", "%a = fadd float %x, 1.0"))
    @test !r.nan && r.lo == 1

    # the root of -0 is -0
    r = returned("""
        define float @f(float %x) {
          %y = call float @llvm.sqrt.f32(float %x)
          ret float %y
        }
        declare float @llvm.sqrt.f32(float)""")
    @test r.negzero && r.lo == 0

    # a branch limits the values behind it, and only there
    guarded(result) = """
        define float @f(float %x) {
          %large = fcmp ogt float %x, 2.0
          br i1 %large, label %then, label %else
        then:
          br label %end
        else:
          br label %end
        end:
          %y = phi float [ $result, %then ], [ 3.0, %else ]
          ret float %y
        }"""
    r = returned(guarded("%x"))
    @test !r.nan && 2 <= r.lo <= 3 && r.hi == Inf32
end
