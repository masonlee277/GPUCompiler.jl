# Passes that packages add to the compiler, after the world that it runs in.

module PassBackend
    using GPUCompiler, LLVM

    struct Params <: AbstractCompilerParams end
    const Job = CompilerJob{NativeCompilerTarget,Params}
    const world = GPUCompiler.FrozenWorld()
    GPUCompiler.compiler_world(@nospecialize(job::Job)) = world
    GPUCompiler.can_safepoint(@nospecialize(job::Job)) = false
    module Runtime end
    GPUCompiler.runtime_module(@nospecialize(job::Job)) = Runtime

    fact(job) = "none"
    kernel(p) = (unsafe_store!(p, 1); unsafe_store!(p, 2); return)

    config(; kwargs...) = CompilerConfig(NativeCompilerTarget(; jlruntime=true), Params(); kwargs...)
    "What the registered passes did."
    function outcomes(; kwargs...)
        job = CompilerJob(methodinstance(typeof(kernel), Tuple{Ptr{Int}}), config(; name="kernel", kwargs...))
        return GPUCompiler.compile((_, meta) -> meta.passes, :llvm, job)
    end
end
GPUCompiler.freeze!(PassBackend.world)

module PassPackage
    using GPUCompiler, LLVM, LLVM.IR
    using GPUCompiler: KernelPass

    # the passes that ran, each with its entry function and whether the module was optimized
    const calls = Tuple{String,String,Bool}[]
    function pass(name; result=nothing, kwargs...)
        function note!(job, mod, entry)
            stores = count(inst isa LLVM.StoreInst for bb in entry.blocks for inst in bb.instructions)
            push!(calls, (name, entry.name, stores == 1))
            return result
        end
        return KernelPass(name, note!; kwargs...)
    end
end

using .PassBackend: outcomes
using .PassPackage: pass
register!(passes...) = GPUCompiler.register_passes!(PassPackage, passes...)
names_on() = PassBackend.config().passes

@testset "registered passes" begin
    before = PassBackend.config()
    @test before.passes == ""
    @test isempty(outcomes())

    # they run in order on the optimized module, with functions that the compiler's world doesn't have
    register!(pass("first"), pass("optional"; on=false), pass("last"))
    @test names_on() == "first,last"
    @test outcomes() == ["first" => "ran", "optional" => "off", "last" => "ran"]
    @test PassPackage.calls == [("first", "kernel", true), ("last", "kernel", true)]

    # the names are part of the configuration, but inference doesn't depend on them
    @test PassBackend.config() !== before
    @test GPUCompiler.cache_owner(before.target, before.params, false) === PassBackend.config().cache_owner
    @test last.(outcomes(; passes="optional,last")) == ["off", "ran", "ran"]
    @test PassBackend.config(; optimize=false).passes == ""
    @test CompilerConfig(PassBackend.config(); toplevel=false).passes == ""

    # methods of a back-end that is loaded after the package
    register!(GPUCompiler.KernelPass("fact", (job, mod, entry) -> PassBackend.fact(job)))
    @test outcomes() == ["fact" => "none"]
    @eval PassBackend fact(job) = "new"
    GPUCompiler.freeze!(PassBackend.world)
    @test outcomes() == ["fact" => "new"]
    register!(pass("first"), pass("optional"; on=false), pass("last"))

    # another package comes behind
    GPUCompiler.register_passes!(PassBackend, pass("other"))
    @test first.(outcomes()) == ["first", "optional", "last", "other"]
    register!(pass("first"))
    @test first.(outcomes()) == ["other", "first"]
    GPUCompiler.register_passes!(PassBackend)

    # switches are read when passes are registered
    withenv("AEOLUS_INFRA_DISABLE" => "first, other", "AEOLUS_INFRA_ENABLE" => "optional") do
        register!(pass("first"), pass("optional"; on=false), pass("last"))
    end
    @test names_on() == "optional,last"

    register!()
    @test names_on() == ""
end

@testset "passes that need another one" begin
    checked, user, user_of_user = pass("checked"), pass("user"; needs="checked"), pass("last"; needs="user")
    register!(checked, user, user_of_user)
    @test all(==("ran"), last.(outcomes()))
    @test last.(outcomes(; passes="user,last")) ==
        ["off", "needs checked: off", "needs user: needs checked: off"]

    register!(user, pass("checked"))
    @test outcomes() == ["user" => "needs checked: not registered", "checked" => "ran"]

    register!(pass("checked"; result="too large"), user, pass("independent"))
    @test outcomes() == ["checked" => "too large", "user" => "needs checked: too large", "independent" => "ran"]
    register!()
end

@testset "the reference" begin
    # `check` looks at what the kernel is without the passes that aren't part of the reference
    checked = String[]
    function check!(job, mod, entry)
        LLVM.@dispose reference = copy(mod) begin
            empty!(PassPackage.calls)
            GPUCompiler.run_reference_passes!(job, reference, reference.functions[entry.name]; behind="check")
            append!(checked, first.(PassPackage.calls))
        end
        return
    end
    register!(pass("early"; reference=true), GPUCompiler.KernelPass("check", check!), pass("ours"),
              pass("theirs"; reference=true), pass("off"; reference=true, on=false))
    @test last.(outcomes()) == ["ran", "ran", "ran", "ran", "off"]
    @test checked == ["theirs"]
    register!()
end
