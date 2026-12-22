using GPUCompiler: share_exact_divisions!

@testset "divisor that is a quotient" begin
    # the inner division is replaced first, while the outer one is still to be done
    for mode in (:div_rn, :rcp_2nr, :rcp_2nr_markstein, :rcp_2nr_all, :rcp_2nr_markstein_all)
        _, ir = transform_function("""
            define float @f(float %a, float %b, float %c) {
              %inner = fdiv float %b, %c
              %other = fdiv float %a, %c
              %outer = fdiv float %a, %inner
              %again = fdiv float %other, %inner
              %s = fadd float %outer, %again
              ret float %s
            }""") do f
            GPUCompiler.shared_divisor_recip!(LLVM.parent(f), mode)
        end
        mode in (:rcp_2nr_all, :rcp_2nr_markstein_all) && @test !occursin("fdiv", ir)
    end
end

@testset "exact shared division" begin
    divide(ir; kwargs...) = transform_function(f -> share_exact_divisions!(f; kwargs...), ir)
    shared = """
        define float @f(float %a, float %b, float %d) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %d
          %s = fadd float %x, %y
          ret float %s
        }"""
    n, ir = divide(shared)
    @test n == 2
    @test occurrences(r"call float @llvm.nvvm.rcp.approx.ftz.f", ir) == 1
    # out of range operands still take the original division
    @test occurrences(r"= fdiv ", ir) == 2
    n, ir = divide(shared; share=false)
    @test n == 0

    # nothing to check if the operands are known to be in range
    n, ir = divide("""
        define float @f(float %a, float %d) {
          %a1 = call float @llvm.maxnum.f32(float %a, float 1.0)
          %a2 = call float @llvm.minnum.f32(float %a1, float 1024.0)
          %d1 = call float @llvm.maxnum.f32(float %d, float 1.0)
          %d2 = call float @llvm.minnum.f32(float %d1, float 1024.0)
          %x = fdiv float %a2, %d2
          ret float %x
        }
        declare float @llvm.maxnum.f32(float, float)
        declare float @llvm.minnum.f32(float, float)""")
    @test n == 1
    @test !occursin("fdiv", ir) && !occursin("br i1", ir)

    # a check for each division would cost what sharing the reciprocal saves
    with_store = """
        define void @f(float* noalias %p, float* noalias %q, float %d) {
          %a = load float, float* %p
          %x = fdiv float %a, %d
          store float %x, float* %p
          %b = load float, float* %q
          %y = fdiv float %b, %d
          store float %y, float* %q
          ret void
        }"""
    n, ir = divide(with_store)
    @test n == 0
    # what uses a quotient, but not memory, can wait for the others
    n, ir = divide("""
        define void @f(float* %p, float* %q, float %a, float %b, float %d, float %e) {
          %x = fdiv float %a, %d
          %u = fdiv float %a, %e
          %z = fadd float %x, %u
          %y = fdiv float %b, %d
          %v = fdiv float %b, %e
          store float %z, float* %p
          %w = fadd float %y, %v
          store float %w, float* %q
          ret void
        }""")
    @test n == 4
    @test occurrences(r"call float @llvm.nvvm.rcp.approx.ftz.f", ir) == 2
    @test occurrences(r"br i1", ir) == 1
    # a division by a quotient has to come later
    n, ir = divide("""
        define float @f(float %a, float %b, float %d) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %d
          %z = fdiv float %x, %y
          %w = fdiv float %d, %y
          %s = fadd float %z, %w
          ret float %s
        }""")
    @test n == 4
    @test occurrences(r"br i1", ir) == 2

    # fast divisions have a cheaper lowering
    n, ir = divide(replace(shared, "fdiv float" => "fdiv afn float"))
    @test n == 0
end
