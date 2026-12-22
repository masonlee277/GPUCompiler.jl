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
