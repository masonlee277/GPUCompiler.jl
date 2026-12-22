using GPUCompiler: drop_nan_guards!

@testset "NaN guards of conversions" begin
    drop(ir) = transform_function(drop_nan_guards!, ir)
    guarded(cond, values; to="i32") = """
        define $to @f(float %x, float %y) {
          %c = fcmp $cond
          %g = select i1 %c, $values
          %i = fptosi float %g to $to
          ret $to %i
        }"""
    for (cond, values) in (("ord float %x, 0.0", "float %x, float 0.0"), ("ord float %x, %x", "float %x, float 0.0"),
                           ("uno float %x, 0.0", "float 0.0, float %x"), ("uno float %x, %x", "float -0.0, float %x"))
        n, ir = drop(guarded(cond, values))
        @test n == 1
        @test occurrences("call i32 @llvm.nvvm.f2i.rz(float %x)", ir) == 1
        @test !occursin("select", ir) && !occursin("fcmp", ir)
    end
    n, ir = drop(replace(guarded("ord float %x, 0.0", "float %x, float 0.0"), "fptosi" => "fptoui"))
    @test n == 1
    @test occursin("@llvm.nvvm.f2ui.rz(float %x)", ir)

    # other values for NaN, other conditions, and other types have to stay
    for ir in (guarded("ord float %x, 0.0", "float %x, float 1.0"), guarded("ord float %x, 0.0", "float 0.0, float %x"),
               guarded("ord float %x, %y", "float %x, float 0.0"), guarded("ogt float %x, 0.0", "float %x, float 0.0"),
               guarded("ord float %y, 0.0", "float %x, float 0.0"), guarded("ord float %x, 0.0", "float %x, float 0.0"; to="i64"))
        @test first(drop(ir)) == 0
    end

    # what else uses the guarded value keeps it
    n, ir = drop("""
        define float @f(float %x) {
          %c = fcmp ord float %x, 0.0
          %g = select i1 %c, float %x, float 0.0
          %i = fptosi float %g to i32
          %t = sitofp i32 %i to float
          %r = fsub float %g, %t
          ret float %r
        }""")
    @test n == 1
    @test occursin("select", ir)
end
