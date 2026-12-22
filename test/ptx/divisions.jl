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

@testset "approximate divisions" begin
    mod = @eval module $(gensym())
        kernel(out, a, b) = (unsafe_store!(out, ifelse(b == 0, 0f0, a / b)); return)
    end
    function division(; kwargs...)
        asm = sprint(io -> PTX.code_native(io, mod.kernel, Tuple{Ptr{Float32},Float32,Float32};
                                           cap=v"7.5", ptx=v"8.0", kernel=true, kwargs...))
        return only(m.match for m in eachmatch(r"\bdiv\.[\w.]+", asm))
    end

    @testset "$backend" for backend in (:nvptx, :nvvm)
        @test division(; backend, prec_div=0) == "div.approx.f32"
        @test division(; backend, prec_div=0, ftz=true) == "div.approx.f32"
        # also where a pass has already chosen the instruction
        @test division(; backend, prec_div=0, math_diet=:sfu_diet_keep_pow) == "div.approx.f32"
        @test division(; backend, prec_div=0, disable="F54div") == "div.full.f32"
        @test division(; backend, prec_div=1) == "div.full.f32"
        @test division(; backend, prec_div=2) == "div.rn.f32"
    end

    @testset "divisions stay instructions" begin
        _, ir = transform_function("""
            declare float @llvm.nvvm.div.full(float, float)
            define float @f(float %a, float %b, <2 x float> %v, double %d) {
              %x = fdiv float %a, %b
              %y = call float @llvm.nvvm.div.full(float %x, float %b)
              %w = fdiv <2 x float> %v, %v
              %e = extractelement <2 x float> %w, i32 0
              %z = fadd float %y, %e
              %q = fdiv double %d, %d
              %t = fptrunc double %q to float
              %s = fadd float %z, %t
              ret float %s
            }""") do f
            GPUCompiler.approximate_fdiv!(LLVM.parent(f))
        end
        @test count("fdiv afn float", ir) == 2
        @test count("fdiv afn <2 x float>", ir) == 1
        @test count("fdiv double", ir) == 1
        @test !occursin("call", ir)
    end

    # NVIDIA documents the error of `div.approx` for divisors from 2^-126 on, but not that it
    # scales smaller ones by 2^24, without which `0 / b` would be NaN. So look at the machine code.
    @testset "scaling of subnormal divisors, $arch" for arch in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120")
        mktempdir() do dir
            path = joinpath(dir, "kernel.ptx")
            write(path, """
                .version 8.7
                .target $arch
                .address_size 64
                .visible .entry kernel(.param .u64 out, .param .f32 a, .param .f32 b) {
                  .reg .u64 %out; .reg .f32 %a, %b, %q;
                  ld.param.u64 %out, [out]; ld.param.f32 %a, [a]; ld.param.f32 %b, [b];
                  div.approx.f32 %q, %a, %b;
                  st.global.f32 [%out], %q;
                  ret;
                }""")
            run(`$(CUDA_Compiler_jll.ptxas()) --gpu-name $arch $path -o $path.cubin`)
            machine_code = read(`$(CUDA_Compiler_jll.nvdisasm()) -c $path.cubin`, String)
            # one comparison with 2^-126, and one product with 2^24 for each operand
            @test count("1.17549435", machine_code) == 1
            @test count("16777216", machine_code) == 2
        end
    end
end
