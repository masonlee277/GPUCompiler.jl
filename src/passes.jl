# passes over the LLVM IR of a kernel that other packages add to the compiler

"""
    KernelPass(name, pass!; on=true)

A pass for [`register_passes!`](@ref). `pass!(job, mod, entry)` changes the optimized module
`mod`, in which `entry` is the function to compile. If it leaves the module alone, it can return
the reason as a `String`.

The `name` is a switch: a pass doesn't run if `AEOLUS_INFRA_DISABLE` lists it, and one that isn't
`on` by default only runs if `AEOLUS_INFRA_ENABLE` does. Passes can share a name.
"""
struct KernelPass
    name::String
    run!::Any
    on::Bool
    KernelPass(name, run!; on=true) = new(name, run!, on)
end

is_enabled(pass::KernelPass) = is_enabled(pass.name) &&
    (pass.on || pass.name in listed_names("AEOLUS_INFRA_ENABLE"))

struct RegisteredPass
    pass::KernelPass
    owner::Module
    world::UInt
end

# Back-ends run the compiler in the world of their own initialization (see `compiler_world`), in
# which the methods of a package that was loaded later don't exist. A package that was loaded earlier
# has to see the methods of the back-end.
run_pass!((; pass, world)::RegisteredPass, @nospecialize(job::CompilerJob), mod::LLVM.Module,
          entry::LLVM.Function) =
    Base.invoke_in_world(max(world, tls_world_age()), pass.run!, job, mod, entry)

# This vector is replaced and not changed, as another task can be compiling.
const registered_passes = Ref(RegisteredPass[])

# the names of the passes that are on, as part of every `CompilerConfig`
const enabled_passes = Ref("")

"""
    register_passes!(owner::Module, passes::KernelPass...)

Have the compiler run these passes of the package `owner`, in this order. They come behind those
of packages that registered theirs earlier, and replace what `owner` has registered before. Call
this in the `__init__` of the package:

```julia
__init__() = GPUCompiler.register_passes!(@__MODULE__, KernelPass("group", group_loads!))
```

The passes run once per kernel, when the back-end has finished the optimized module. Only what a
back-end does in `finish_kernel!` comes behind them. `compile` returns what they did as `meta.passes`.

Code that was compiled with other passes isn't used again: their names are part of the
[`CompilerConfig`](@ref). Inference doesn't depend on them.
"""
function register_passes!(owner::Module, passes::KernelPass...)
    world = Base.get_world_counter()
    others = filter(p -> p.owner !== owner, registered_passes[])
    registered_passes[] = [others; [RegisteredPass(pass, owner, world) for pass in passes]]
    names = unique(p.pass.name for p in registered_passes[] if is_enabled(p.pass))
    enabled_passes[] = join(names, ',')
    return
end

"Whether the passes with this `name` are on for `job`."
runs_pass(@nospecialize(job::CompilerJob), name::String) =
    name in eachsplit(job.config.passes, ',')

# Run the registered passes that the job asks for. Returns the name of each registered pass with
# "ran" or the reason why it didn't.
function run_passes!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry::LLVM.Function)
    outcomes = Pair{String,String}[]
    for registered in registered_passes[]
        pass = registered.pass
        outcome = if !runs_pass(job, pass.name)
            "off"
        else
            reason = run_pass!(registered, job, mod, entry)
            verify_behind("the pass $(pass.name)", mod)
            reason isa String ? reason : "ran"
        end
        push!(outcomes, pass.name => outcome)
    end
    return outcomes
end

@public KernelPass, register_passes!, runs_pass
