@testset "optional passes" begin
    settings(f, disable) = withenv(f, "AEOLUS_INFRA_DISABLE" => disable)
    @test settings(GPUCompiler.default_disabled, "F56, F93") == "F56,F93"
    @test settings(() -> GPUCompiler.is_enabled("F56"), nothing)
    @test !settings(() -> GPUCompiler.is_enabled("F56"), "F93, F56")
end
