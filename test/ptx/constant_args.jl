# a compiler that knows the value of some arguments of the kernel
struct ConstantParams <: GPUCompiler.AbstractCompilerParams
    values::Any
end
const ConstantJob = CompilerJob{PTXCompilerTarget, ConstantParams}
GPUCompiler.runtime_module(::ConstantJob) = TestRuntime
GPUCompiler.constant_arguments(@nospecialize(job::ConstantJob)) = job.config.params.values

struct Parameters
    exponent::Float32
    offset::Float32
    add_offset::Bool
end

@testset "constant arguments" begin
    function kernel(x::Core.LLVMPtr{Float32,1}, p::Parameters)
        v = unsafe_load(x)
        p.add_offset && (v += p.offset)
        unsafe_store!(x, v * p.exponent)
        return
    end
    types = Tuple{Core.LLVMPtr{Float32,1}, Parameters}
    source = methodinstance(typeof(kernel), types, Base.get_world_counter())
    function llvm(values; disable="")
        target = PTXCompilerTarget(; cap=v"7.0", ptx=v"6.0", disable)
        config = CompilerConfig(target, ConstantParams(values); kernel=true, name="kernel")
        JuliaContext() do _
            string(first(GPUCompiler.compile(:llvm, CompilerJob(source, config))))
        end
    end
    parameters(ir) = match(r"define [^@]*@kernel\((.*)\)", ir)[1]

    plain = llvm(())
    @test occursin("fadd", plain) && !occursin("3.000000e+00", plain)
    without = llvm((3 => Parameters(3, 1, false),))
    @test occursin(r"fmul float %\w+, 3.000000e\+00", without) && !occursin("fadd", without)
    with = llvm((3 => Parameters(3, 1, true),))
    @test occursin(r"fmul float %\w+, 3.000000e\+00", with) && occursin(r"fadd float %\w+, 1.000000e\+00", with)
    # the kernel is launched as before
    @test parameters(without) == parameters(with) == parameters(plain)
    off = llvm((3 => Parameters(3, 1, false),); disable="F18")
    @test occursin("fadd", off) && !occursin("3.000000e+00", off)

    @test_throws "is a" llvm((3 => 1f0,))
end
