@testset "optional passes" begin
    mod = @eval module $(gensym())
        using Core: LLVMPtr
        const Ptr32 = LLVMPtr{Float32,1}
        function two_sums!(r::Ptr32, x::Ptr32)
            a, b, c, d = ntuple(i -> unsafe_load(x, i), Val(4))
            unsafe_store!(r, a + b, 1)
            unsafe_store!(r, c + d, 2)
            return
        end
    end
    settings(f, disable, enable) =
        withenv(f, "AEOLUS_INFRA_DISABLE" => disable, "AEOLUS_INFRA_ENABLE" => enable)
    has_pairs(disable, enable) = settings(disable, enable) do
        occursin("f32x2", sprint(io -> PTX.code_native(io, mod.two_sums!, Tuple{mod.Ptr32,mod.Ptr32};
                                                       kernel=true, raw=true, cap=v"10.0", ptx=v"8.6")))
    end

    # pairs of operations are only made on request
    @test !has_pairs(nothing, nothing)
    @test has_pairs(nothing, "F19P")
    @test !has_pairs("F19", "F19P")
    @test !has_pairs("F19P", nothing)

    @test settings(GPUCompiler.default_disabled, "F56, F57", nothing) == "F56,F57,F19P"
    @test settings(GPUCompiler.default_disabled, "F56, F57", "F19P") == "F56,F57"
end
