@testset "optional passes" begin
    settings(f, disable, enable) =
        withenv(f, "AEOLUS_INFRA_DISABLE" => disable, "AEOLUS_INFRA_ENABLE" => enable)
    optional = GPUCompiler.OFF_BY_DEFAULT
    @test settings(GPUCompiler.default_disabled, "F56, F93", nothing) == join(["F56", "F93", optional...], ',')
    @test settings(GPUCompiler.default_disabled, "F56, F93", "F28") == join(["F56", "F93", setdiff(optional, ["F28"])...], ',')
    @test settings(() -> GPUCompiler.is_enabled("F56"), nothing, nothing)
    @test !settings(() -> GPUCompiler.is_enabled("F56"), "F93, F56", nothing)
end
