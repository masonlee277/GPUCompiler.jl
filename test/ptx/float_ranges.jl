using GPUCompiler: FPRange, analyze_ranges, fold_ranges!, range_at

@testset "floating-point ranges" begin
    fold(ir; kwargs...) = transform_function(f -> DomTree(tree -> fold_ranges!(f, tree; kwargs...), f), ir)

    # a guard that the operand of `max` makes redundant
    n, ir = fold("""
        define float @f(float %x) {
          %floor = call float @llvm.maximum.f32(float %x, float 1.0)
          %positive = fcmp ogt float %floor, 0.0
          %y = select i1 %positive, float %floor, float 2.0
          ret float %y
        }
        declare float @llvm.maximum.f32(float, float)""")
    # NaN passes through `maximum`, and is not greater than zero
    @test n == 0
    n, ir = fold("""
        define float @f(float %x) {
          %floor = call float @llvm.maxnum.f32(float %x, float 1.0)
          %positive = fcmp ogt float %floor, 0.0
          %y = select i1 %positive, float %floor, float 2.0
          ret float %y
        }
        declare float @llvm.maxnum.f32(float, float)""")
    @test n > 0

    # `max(x, 0)` turns -0 into 0, so it has to stay if `x` can be -0
    clamp_square(op) = """
        define float @f(float %x) {
          %s = $op
          %y = call float @llvm.maxnum.f32(float %s, float 0.0)
          ret float %y
        }
        declare float @llvm.maxnum.f32(float, float)
        declare float @llvm.sqrt.f32(float)"""
    n, ir = fold(clamp_square("call float @llvm.sqrt.f32(float %x)"))
    @test n == 0

    # a loaded value can be anything
    n, ir = fold("""
        define i1 @f(float* %p) {
          %x = load float, float* %p
          %ordered = fcmp ord float %x, %x
          ret i1 %ordered
        }""")
    @test n == 0
end
