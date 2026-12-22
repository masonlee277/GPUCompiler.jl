using GPUCompiler: split_ordinary_powers!

@testset "powers of ordinary numbers" begin
    split(ir; kwargs...) = transform_function(f -> split_ordinary_powers!(LLVM.parent(f); kwargs...), ir)
    powers = """
        define float @f(float %a, float %b) {
          %x = call float @__nv_powf(float %a, float %b)
          %y = call float @__nv_powf(float %x, float 0x3FFCF5C280000000)
          ret float %y
        }
        define internal float @__nv_powf(float %a, float %b) {
          ret float %a
        }"""
    for same_bits in (true, false)
        n, ir = split(powers; same_bits)
        @test n == 2
        @test occurrences(r"= call float @ordinary_powf\(", ir) == 2
        # other operands are left to the library
        @test occurrences(r"= call float @__nv_powf\(", ir) == 1
        @test occurrences("@special_powf", ir) == 0
        @test occurrences("define internal", ir) == 2
    end

    n, ir = split("define float @f(float %a) {\n ret float %a\n}\ndeclare float @__nv_powf(float, float)")
    @test n == 0
    @test !occursin("ordinary_powf", ir)
end
