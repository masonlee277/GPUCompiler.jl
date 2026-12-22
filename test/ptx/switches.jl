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
    @test has_pairs(nothing, "F19")
    @test !has_pairs("F19", "F19")

    @test settings(GPUCompiler.default_disabled, "F56, F93", nothing) == "F56,F93,F19,F28,F76"
    @test settings(GPUCompiler.default_disabled, "F56, F93", "F19") == "F56,F93,F28,F76"
    @test settings(() -> GPUCompiler.is_enabled("F56"), nothing, nothing)
    @test !settings(() -> GPUCompiler.is_enabled("F56"), "F93, F56", nothing)
end
