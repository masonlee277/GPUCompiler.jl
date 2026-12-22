for backend in (:nvptx, :nvvm)
if backend === :nvvm && !PTX.nvvm_available()
    @warn "libNVVM from CUDA 13.5+ not available; skipping PTX tests with the NVVM back-end"
    continue
end
@testset "$backend" begin

@testset "IR" begin

@testset "exceptions" begin
    # plain exceptions should get lowered to a call to the GPU run-time, not a
    # jl_throw referencing a jl_value_t representing the exception
    @test @filecheck PTX.code_llvm(Tuple{}; backend, dump_module=true) do
        @check_not "jl_throw"
        @check "gpu_report_exception"
        throw(DivideError())
    end
end

@testset "functions named like throw functions" begin
    # only calls to the run-time's throw functions are lowered, not calls to a
    # Julia function whose name happens to contain one of their names
    mod = @eval module $(gensym())
        @noinline handle_jl_error(x) = x > 0 ? x + 1 : x - 1
        kernel(p, x) = (unsafe_store!(p, handle_jl_error(x)); nothing)
    end
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check "call {{.*}}handle_jl_error"
        @check "store"
        @check_not "gpu_report_exception"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int},Int}; backend)
    end
end

@testset "atomic errors" begin
    # `jl_atomic_error` is one of codegen's throw functions too
    mod = @eval module $(gensym())
        mutable struct Atomic
            @atomic x::Int
        end
        kernel(p, a) = (unsafe_store!(p, getfield(a, :x, :not_atomic)); nothing)
    end
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check_not "atomic_error"
        @check "gpu_report_exception"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int},mod.Atomic}; backend)
    end
end

@testset "bounds-checked loops" begin
    mod = @eval module $(gensym())
        @inline function load(ptr, len, i)
            (i - 1) % UInt < len % UInt || throw(BoundsError())
            return unsafe_load(ptr, i)
        end
        # the check on `a` isn't on the induction variable, so IRCE can't remove it
        function dot(c, a, b, len, n, m, stride)
            acc = 0f0
            for k in 1:n
                acc += load(a, len, m + (k - 1) * stride) * load(b, len, k)
            end
            unsafe_store!(c, acc)
            return
        end
    end
    types = Tuple{Ptr{Float32},Ptr{Float32},Ptr{Float32},Int,Int,Int,Int}

    # the check's side exit is weighed as unlikely, which lets LLVM 23+ runtime-unroll the loop
    if LLVM.version() >= v"23"
        @test @filecheck begin
            @check_label "define void @{{.*}}dot"
            @check "epil"
            PTX.code_llvm(mod.dot, types)
        end
    end
end

@testset "exception sites" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler
        function kernel(p, i)
            i == 1 && GPUCompiler.@gputhrow "FirstError" "first reason"
            i == 2 && GPUCompiler.@gputhrow "SecondError" "second reason"
            unsafe_store!(p, i)
            return
        end
    end
    types = Tuple{Ptr{Int},Int}
    line = first(methods(mod.kernel)).line

    # the sites share a single report of their id, which the test runtime stores
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}kernel"
        @check_not "julia.gpu.exception_site_id"
        @check_not "gpu_report_exception"
        @check_label "exception:"
        @check "phi i32 [ {{[12]}}, %{{.*}} ], [ {{[12]}}, %{{.*}} ]"
        @check "store i32"
        @check "trap"
        PTX.code_llvm(mod.kernel, types; backend, exception_sites=true, kernel=true, debug_level=1)
    end

    _, meta = PTX.code_execution(mod.kernel, types; backend, exception_sites=true, debug_level=1)
    @test sort(meta.exception_sites; by=site -> site.name) ==
          [GPUCompiler.ExceptionSite("FirstError", "first reason", []),
           GPUCompiler.ExceptionSite("SecondError", "second reason", [])]

    # with backtraces, which start at the caller of `@gputhrow`
    _, meta = PTX.code_execution(mod.kernel, types; backend, exception_sites=true, debug_level=2)
    @test length(meta.exception_sites) == 2
    for site in meta.exception_sites
        frame = only(site.frames)
        @test frame.func == "kernel"
        @test frame.line == line + (site.name == "FirstError" ? 1 : 2)
    end

    # at debug level 0, nothing is known about the exception
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}kernel"
        @check_not "phi i32"
        @check "store i32 0"
        PTX.code_llvm(mod.kernel, types; backend, exception_sites=true, kernel=true, debug_level=0)
    end
    _, meta = PTX.code_execution(mod.kernel, types; backend, exception_sites=true, debug_level=0)
    @test isempty(meta.exception_sites)

    # back-ends that don't opt in are unaffected (the test runtime's `signal_exception`
    # doesn't validate)
    _, meta = PTX.code_execution(mod.kernel, types; backend, debug_level=1, validate=false)
    @test !haskey(meta, :exception_sites)
    @test @filecheck begin
        @check "gpu_report_exception"
        @check_not "gpu_exception_site"
        PTX.code_llvm(mod.kernel, types; backend, kernel=true, debug_level=1)
    end

    # sites in runtime functions that optimization introduces calls to (`gc_pool_alloc`,
    # which reports running out of memory) are numbered along with the kernel's
    mod = @eval module $(gensym())
        import ..GPUCompiler
        mutable struct Box
            x::Int
        end
        @noinline value(b) = b.x
        function kernel(p, i)
            unsafe_store!(p, value(Box(i)))
            i == 0 && GPUCompiler.@gputhrow "Error" "reason"
            return
        end
    end
    _, meta = PTX.code_execution(mod.kernel, Tuple{Ptr{Int},Int};
                                 backend, exception_sites=true, debug_level=1)
    @test length(meta.exception_sites) == 2
    @test GPUCompiler.ExceptionSite("Error", "reason", []) in meta.exception_sites
end

@testset "exception sites in a fresh session" begin
    # back-ends opt in after GPUCompiler's precompiled pipeline was inferred without their
    # method. code coverage recompiles that pipeline, so check without it.
    script = """
        using GPUCompiler, NVPTX_LLVM_Backend_jll
        include($(repr(joinpath(@__DIR__, "helpers", "runtime.jl"))))
        include($(repr(joinpath(@__DIR__, "helpers", "ptx.jl"))))
        function kernel(p, i)
            i == 1 && GPUCompiler.@gputhrow "Error" "reason"
            unsafe_store!(p, i)
            return
        end
        _, meta = PTX.code_execution(kernel, Tuple{Ptr{Int},Int};
                                     exception_sites=true, debug_level=1)
        meta.exception_sites == [GPUCompiler.ExceptionSite("Error", "reason", [])] || exit(1)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout, stderr))
end

LLVM.version() >= v"17" && @testset "alignment inference" begin
    # accesses get the alignment that can be proven, here from that of a global, which the
    # back-end needs to vectorize them
    mod = @eval module $(gensym())
        kernel(i::Int) = Base.llvmcall(("""
            @shmem = internal addrspace(3) global [64 x i64] zeroinitializer, align 16
            define i64 @entry(i64 %i) #0 {
              %j = xor i64 %i, 1
              %q = getelementptr inbounds i64, ptr addrspace(3) @shmem, i64 %j
              store i64 %i, ptr addrspace(3) %q, align 1
              %p = getelementptr inbounds i64, ptr addrspace(3) @shmem, i64 %i
              %v = load i64, ptr addrspace(3) %p, align 1
              ret i64 %v
            }
            attributes #0 = { alwaysinline }""", "entry"), Int, Tuple{Int}, i)
    end
    @test @filecheck begin
        @check "store i64 {{.*}}, ptr addrspace(3) {{.*}}, align 8"
        @check "load i64, ptr addrspace(3) {{.*}}, align 8"
        PTX.code_llvm(mod.kernel, Tuple{Int}; backend)
    end
end

:NVPTX in LLVM.backends() && @testset "middle-end subtarget" begin
    # the cost model needs the device's subtarget to know whether `half` pairs can be
    # multiplied as a vector (issue #1191). both loads come first, as the pointers may alias
    mod = @eval module $(gensym())
        using Core.Intrinsics: pointerref, pointerset
        function kernel(y, x)
            a, b = pointerref(x, 1, 4), pointerref(x, 2, 2)
            pointerset(y, Float16(60) * a + Float16(127), 1, 4)
            pointerset(y, Float16(60) * b + Float16(127), 2, 2)
            return
        end
    end
    tt = Tuple{Ptr{Float16}, Ptr{Float16}}
    @test @filecheck begin
        @check_not "fmul half"
        @check "fmul <2 x half>"
        @check_not "fmul half"
        PTX.code_llvm(mod.kernel, tt; backend, fuse_products=false)
    end
    # sm_52 has no `half` arithmetic, and libNVVM doesn't support it
    backend === :nvptx && @test @filecheck begin
        @check_not "fmul <2 x half>"
        PTX.code_llvm(mod.kernel, tt; backend, fuse_products=false, cap=v"5.2")
    end

    # the CPU is the newest that the in-process LLVM knows, without architecture-specific
    # features, and the PTX ISA isn't forced below what that CPU needs (which LLVM 22+
    # rejects), as libNVVM targets ignore it
    function machine_cpu(; kwargs...)
        tm = GPUCompiler.llvm_machine(PTXCompilerTarget(; backend, kwargs...))
        cpu = tm.cpu
        dispose(tm)
        return cpu
    end
    @test machine_cpu(cap=v"7.5") == "sm_75"
    @test machine_cpu(cap=v"7.4") == "sm_72"
    @test machine_cpu(cap=v"1.0") == ""
    newest = machine_cpu(cap=v"99.0", ptx=v"99.0")
    @test startswith(newest, "sm_") && isdigit(last(newest))
    @test startswith(machine_cpu(cap=v"10.0", ptx=v"6.0"), "sm_")
end

# the reflected architecture is the device's, also when the in-process LLVM doesn't know it
LLVM.version() >= v"17" && @testset "NVVM reflection" begin
    mod = @eval module $(gensym())
        # the key passed directly, and through an address space cast as clang does
        arch() = Base.llvmcall(("""
            @key = private unnamed_addr constant [12 x i8] c"__CUDA_ARCH\\00"
            @key_const = private unnamed_addr addrspace(4) constant [12 x i8] c"__CUDA_ARCH\\00"
            declare i32 @llvm.nvvm.reflect(ptr)
            define i32 @entry() #0 {
              %a = call i32 @llvm.nvvm.reflect(ptr @key)
              %b = call i32 @llvm.nvvm.reflect(ptr addrspacecast (ptr addrspace(4) @key_const to ptr))
              %v = add i32 %a, %b
              ret i32 %v
            }
            attributes #0 = { alwaysinline }""", "entry"), Int32, Tuple{})
        kernel(p) = (unsafe_store!(p, arch()); nothing)
    end
    @test @filecheck begin
        @check_not "llvm.nvvm.reflect"
        @check "store i32 2420"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int32}}; backend, cap=v"12.1", ptx=v"8.8",
                      dump_module=true)
    end
end

@testset "stack objects copied through a loop" begin
    # a struct carried through a loop is copied in and out of a dynamically indexed `Ref`;
    # the copies of the loop-carried state can be promoted to registers, leaving the `Ref`
    # as the only stack object
    mod = @eval module $(gensym())
        struct State
            values::NTuple{63,Float32}
            steps::Int32
        end
        @inline function advance(state::State, i)
            updated = Ref(state)
            GC.@preserve updated begin
                ptr = Ptr{Float32}(Base.unsafe_convert(Ptr{State}, updated))
                unsafe_store!(ptr, unsafe_load(ptr, mod1(5i, 63)) + 1f0, mod1(i, 63))
            end
            next = updated[]
            return State(next.values, next.steps + Int32(1))
        end
        function kernel(out, start, steps, rounds)
            state = State(start.values, steps)
            for i in 1:rounds
                state = advance(state, i + Int(state.steps))
            end
            unsafe_store!(out, state.values[1] + state.steps)
            return
        end
    end
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}kernel"
        @check "alloca"
        @check_not "alloca"
        @check_not "llvm.memcpy"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Float32},mod.State,Int32,Int};
                      backend, kernel=true)
    end
end

@testset "synchronization scopes" begin
    # front-ends spell scopes like LLVM's SPIR-V back-end; they're renamed for the target
    mod = @eval module $(gensym())
        kernel() = Base.llvmcall("""
            fence syncscope("singlethread") seq_cst
            fence syncscope("subgroup") seq_cst
            fence syncscope("device") seq_cst
            fence syncscope("workgroup") seq_cst
            fence seq_cst
            fence syncscope("cluster") seq_cst
            fence syncscope("device-mem-global") acquire
            fence syncscope("workgroup-mem-local+image") release
            ret void
            """, Nothing, Tuple{})
    end
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check "fence syncscope(\"singlethread\") seq_cst"
        @check "fence syncscope(\"block\") seq_cst"
        @check "fence syncscope(\"device\") seq_cst"
        @check "fence syncscope(\"block\") seq_cst"
        @check "fence seq_cst"
        @check "fence syncscope(\"cluster\") seq_cst"
        # PTX orders all memory, so the memory a scope names is dropped
        @check "fence syncscope(\"device\") acquire"
        @check "fence syncscope(\"block\") release"
        PTX.code_llvm(mod.kernel, Tuple{}; backend)
    end
end

@testset "atomic validation" begin
    # validate textual IR, with NVPTX's synchronization scopes, for a PTX target
    function validate_atomics(body; cap, ptx=v"8.4", system_atomics=true)
        source = methodinstance(typeof(identity), Tuple{Int}, Base.get_world_counter())
        target = PTXCompilerTarget(; cap, ptx, system_atomics, backend)
        job = CompilerJob(source, CompilerConfig(target, PTX.CompilerParams(); kernel=true))
        Context(; opaque_pointers=true) do ctx
            mod = parse(LLVM.Module, """
                target datalayout = "$(GPUCompiler.llvm_datalayout(target))"
                define void @kernel(ptr addrspace(1) %p, ptr addrspace(3) %s,
                                    ptr addrspace(7) %c, ptr addrspace(5) %l, ptr %g) {
                  $body
                  ret void
                }""")
            join(first.(GPUCompiler.validate_ir(job, mod)), "\n")
        end
    end

    @testset "unsupported" begin
        for (body, target, reason) in (
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"agent\") monotonic, align 4",
                 (; cap=v"7.0"), "atomic operation with synchronization scope \"agent\""),
                ("fence syncscope(\"agent\") seq_cst",
                 (; cap=v"7.0"), "fence with synchronization scope \"agent\""),
                ("%a = atomicrmw add ptr addrspace(5) %l, i32 1 syncscope(\"device\") monotonic, align 4",
                 (; cap=v"7.0"), "atomic operation in address space 5"),
                ("%a = atomicrmw add ptr addrspace(7) %c, i32 1 syncscope(\"cluster\") monotonic, align 4",
                 (; cap=v"8.0"), "atomic operation on shared::cluster memory"),
                ("%a = load atomic fp128, ptr addrspace(1) %p syncscope(\"device\") monotonic, align 16",
                 (; cap=v"9.0"), "atomic operation on a fp128 value"),
                ("%a = cmpxchg ptr addrspace(1) %p, i128 0, i128 1 syncscope(\"device\") monotonic monotonic, align 16",
                 (; cap=v"8.0", ptx=v"7.8"), "128-bit atomic operation (requires compute capability 9.0 and PTX ISA 8.3)"),
                ("%a = atomicrmw xchg ptr addrspace(1) %p, i128 1 syncscope(\"device\") monotonic, align 16",
                 (; cap=v"9.0", ptx=v"8.0"), "128-bit atomic operation (requires compute capability 9.0 and PTX ISA 8.3)"),
                ("%a = cmpxchg ptr addrspace(1) %p, i128 0, i128 1 monotonic monotonic, align 16",
                 (; cap=v"9.0", ptx=v"8.3"), "system-scope 128-bit atomic operation (requires PTX ISA 8.4)"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i64 1 syncscope(\"device\") monotonic, align 4",
                 (; cap=v"7.0"), "atomic operation with alignment 4 (requires at least 8-byte alignment)"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4",
                 (; cap=v"5.2"), "system-scope atomic operation (requires compute capability 6.0"),
                ("%a = cmpxchg ptr %g, i32 0, i32 1 monotonic monotonic, align 4",
                 (; cap=v"5.2"), "system-scope atomic operation (requires compute capability 6.0"),
                ("%a = atomicrmw fadd ptr addrspace(1) %p, double 1.0 seq_cst, align 8",
                 (; cap=v"5.2"), "system-scope atomic operation (requires compute capability 6.0"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4",
                 (; cap=v"6.1", system_atomics=false), "system-scope atomic operation (not supported on this platform"),
                ("%a = load atomic i128, ptr addrspace(1) %p syncscope(\"device\") seq_cst, align 16",
                 (; cap=v"9.0"), "sequentially-consistent 128-bit atomic load or store"),
                ("store atomic i128 0, ptr addrspace(1) %p syncscope(\"device\") seq_cst, align 16",
                 (; cap=v"9.0"), "sequentially-consistent 128-bit atomic load or store"),
            )
            @test occursin(reason, validate_atomics(body; target...))
        end
    end

    @testset "supported" begin
        for (body, target) in (
                # system scope where it doesn't need system-scope atomics
                ("%a = atomicrmw add ptr addrspace(3) %s, i32 1 monotonic, align 4", (; cap=v"5.2")),
                ("%a = load atomic i32, ptr addrspace(1) %p acquire, align 4\nstore atomic i32 %a, ptr addrspace(1) %p release, align 4",
                 (; cap=v"5.2", system_atomics=false)),
                ("fence seq_cst", (; cap=v"5.2", system_atomics=false)),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"device\") monotonic, align 4", (; cap=v"5.2")),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4", (; cap=v"6.0")),
                # a cluster is a block before sm_90
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"cluster\") monotonic, align 4\nfence syncscope(\"cluster\") acquire",
                 (; cap=v"8.0", ptx=v"7.8")),
                ("%a = atomicrmw add ptr addrspace(7) %c, i32 1 syncscope(\"cluster\") monotonic, align 4", (; cap=v"9.0", ptx=v"7.8")),
                # operations NVPTX expands
                ("%a = atomicrmw nand ptr addrspace(1) %p, i8 1 syncscope(\"block\") monotonic, align 1", (; cap=v"5.2")),
                ("%a = atomicrmw fmax ptr %g, half 1.0 syncscope(\"singlethread\") monotonic, align 2", (; cap=v"5.2")),
                ("%a = load atomic ptr, ptr addrspace(1) %p unordered, align 8", (; cap=v"5.2")),
                ("%a = cmpxchg ptr addrspace(1) %p, i128 0, i128 1 syncscope(\"device\") seq_cst seq_cst, align 16",
                 (; cap=v"9.0", ptx=v"8.3")),
                ("%a = load atomic i128, ptr addrspace(1) %p acquire, align 16", (; cap=v"9.0", ptx=v"8.4")),
            )
            @test validate_atomics(body; target...) == ""
        end
    end

    # the platform restriction is part of the target identity
    @test hash(PTXCompilerTarget(cap=v"6.1")) !=
          hash(PTXCompilerTarget(cap=v"6.1", system_atomics=false))
end

@testset "atomics on the stack" begin
    # atomics on the thread's own memory become plain accesses
    # (typed-pointer IR, which also parses with opaque pointers)
    mod = @eval module $(gensym())
        rmw(v) = Base.llvmcall("""
            %a = alloca i32, align 4
            store i32 1, i32* %a, align 4
            %old = atomicrmw add i32* %a, i32 %0 monotonic, align 4
            ret i32 %old""", Int32, Tuple{Int32}, v)
        cmpxchg(v) = Base.llvmcall("""
            %a = alloca i32, align 4
            store i32 1, i32* %a, align 4
            %r = cmpxchg volatile i32* %a, i32 1, i32 %0 seq_cst seq_cst, align 4
            %old = extractvalue { i32, i1 } %r, 0
            ret i32 %old""", Int32, Tuple{Int32}, v)
        load_store(v) = Base.llvmcall("""
            %a = alloca i32, align 4
            %g = addrspacecast i32* %a to i32 addrspace(5)*
            store atomic i32 %0, i32 addrspace(5)* %g release, align 4
            %old = load atomic i32, i32* %a acquire, align 4
            ret i32 %old""", Int32, Tuple{Int32}, v)
        local_arg(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(5)* %0 to i32 addrspace(5)*
            %old = atomicrmw xchg i32 addrspace(5)* %p, i32 %1 seq_cst, align 4
            ret i32 %old""", Int32, Tuple{Core.LLVMPtr{Int32,5}, Int32}, p, v)
        kernel(v) = (rmw(v); nothing)
    end
    for (f, types) in ((mod.rmw, Tuple{Int32}), (mod.cmpxchg, Tuple{Int32}),
                       (mod.load_store, Tuple{Int32}),
                       (mod.local_arg, Tuple{Core.LLVMPtr{Int32,5}, Int32}))
        for optimize in (true, false)
            ir = sprint(io->PTX.code_llvm(io, f, types; backend, optimize))
            @test !occursin(r"atomicrmw |cmpxchg |load atomic |store atomic ", ir)
        end
        # NVPTX selects an `atom.local` for `cmpxchg`, which ptxas rejects
        asm = sprint(io->PTX.code_native(io, f, types; backend))
        @test !occursin(r"\batom\.|\.(relaxed|acquire|release)\.", asm)
    end
    # the volatile `cmpxchg` keeps its volatile accesses
    @test @filecheck begin
        @check "load volatile i32"
        @check "store volatile i32"
        PTX.code_llvm(mod.cmpxchg, Tuple{Int32}; backend)
    end

    # they aren't validated either, as they don't need atomic instructions
    # (on an architecture without system-scope atomics, which libNVVM doesn't support)
    backend === :nvptx &&
        @test PTX.code_execution(mod.kernel, Tuple{Int32}; backend, cap=v"5.2") isa Tuple
end

@testset "atomics on generic pointers" begin
    # atomics on generic pointers that may point to the stack check whether they do
    mod = @eval module $(gensym())
        rmw(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            %old = atomicrmw add i32* %p, i32 %1 syncscope("block") monotonic, align 4
            ret i32 %old""", Int32, Tuple{Ptr{Int32}, Int32}, p, v)
        cmpxchg(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            %r = cmpxchg weak volatile i32* %p, i32 1, i32 %1 seq_cst acquire, align 4
            %old = extractvalue { i32, i1 } %r, 0
            ret i32 %old""", Int32, Tuple{Ptr{Int32}, Int32}, p, v)
        load_store(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            store atomic i32 %1, i32* %p release, align 4
            %old = load atomic i32, i32* %p monotonic, align 4
            ret i32 %old""", Int32, Tuple{Ptr{Int32}, Int32}, p, v)
        unordered(p) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            %old = load atomic i32, i32* %p unordered, align 4
            ret i32 %old""", Int32, Tuple{Ptr{Int32}}, p)
        global_cast(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
            %g = addrspacecast i32 addrspace(1)* %p to i32*
            %old = atomicrmw add i32* %g, i32 %1 monotonic, align 4
            ret i32 %old""", Int32, Tuple{Core.LLVMPtr{Int32,1}, Int32}, p, v)
    end

    for optimize in (true, false)
        # the original operation for other memory, plain accesses for local memory
        @test @filecheck begin
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "[[OLD:%[^ ]+]] = load i32,"
            @check "[[NEW:%[^ ]+]] = add i32 [[OLD]]"
            @check "store i32 [[NEW]]"
            @check "atomicrmw add {{.*}} syncscope(\"block\") monotonic, align 4{{.*}}, !noalias.addrspace"
            @check "phi i32 [ [[OLD]]"
            @check_not "atomicrmw"
            PTX.code_llvm(mod.rmw, Tuple{Ptr{Int32}, Int32}; backend, optimize, raw=true)
        end
        @test @filecheck begin
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "load volatile i32"
            @check "store volatile i32"
            @check "cmpxchg weak volatile {{.*}} seq_cst acquire, align 4{{.*}}, !noalias.addrspace"
            PTX.code_llvm(mod.cmpxchg, Tuple{Ptr{Int32}, Int32}; backend, optimize, raw=true)
        end
        @test @filecheck begin
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "store atomic i32 {{.*}} release, align 4{{.*}}, !noalias.addrspace"
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "load atomic i32{{.*}} monotonic, align 4{{.*}}, !noalias.addrspace"
            PTX.code_llvm(mod.load_store, Tuple{Ptr{Int32}, Int32}; backend, optimize, raw=true)
        end
    end

    # not for Julia's unordered heap-reference accesses, or pointers to other memory
    @test @filecheck begin
        @check_not "isspacep"
        @check "load atomic i32{{.*}} unordered"
        PTX.code_llvm(mod.unordered, Tuple{Ptr{Int32}}; backend)
    end
    @test @filecheck begin
        @check_not "isspacep"
        @check "atomicrmw add"
        PTX.code_llvm(mod.global_cast, Tuple{Core.LLVMPtr{Int32,1}, Int32}; backend)
    end

    # checked atomics aren't checked again, and the checks are inlined
    Context() do ctx
        ir = parse(LLVM.Module, """
            define i32 @f(i32* %p, i32 %v) {
              %old = atomicrmw add i32* %p, i32 %v monotonic, align 4
              ret i32 %old
            }""")
        @test GPUCompiler.lower_local_atomics!(ir)
        @test !GPUCompiler.lower_local_atomics!(ir)
        @test [LLVM.name(f) for f in ir.functions] == ["f", "llvm.nvvm.isspacep.local"]
    end
    # neither are ones whose `!noalias.addrspace` otherwise rules out local memory
    Context() do ctx
        for (ranges, checked) in (("i32 5, i32 6", false), ("i32 0, i32 -1", false),
                                  ("i32 7, i32 6", false), ("i32 3, i32 4", true))
            ir = parse(LLVM.Module, """
                define void @f(i32* %p) {
                  %old = atomicrmw add i32* %p, i32 1 monotonic, align 4, !noalias.addrspace !0
                  ret void
                }
                !0 = !{$ranges}""")
            @test GPUCompiler.lower_local_atomics!(ir) == checked
        end
    end

    asm = sprint(io->PTX.code_native(io, mod.cmpxchg, Tuple{Ptr{Int32}, Int32}; backend))
    @test occursin("isspacep.local", asm)
    @test occursin("atom.acquire.sys.cas.b32", asm)
end

@testset "kernel state survives a runtime rebuild" begin
    # Clearing the runtime cache forces the library link inside `emit_llvm` to rebuild
    # the runtime (nested compilation); the kernel must still get its state argument
    # afterwards.
    mod = @eval module $(gensym())
        function kernel(x)
            x < 1 && throw(DivideError())
            return
        end
    end
    Base.@lock GPUCompiler.runtime_libs_lock empty!(GPUCompiler.runtime_libs)
    ir = sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{Int}; backend, kernel=true, dump_module=true)
    end
    @test occursin("gpu_report_exception", ir)
    @test occursin("[1 x i64] %state", ir)
end

@testset "global variable relocation" begin
    # Julia-object references must remain declarations until relocation lowering. Null
    # definitions would let GlobalOpt fold comparisons against them.
    mod = @eval module $(gensym())
        kernel(name::Symbol) = name === :var ? 1 : 2
    end
    # `patch=true` keeps the slot symbolic instead of resolving it into the IR.
    ir = sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{Symbol}; backend, dump_module=true, patch=true)
    end
    # Julia embeds the Symbol pointer before exposing the IR to GPUCompiler when it
    # can't emit relocatable global metadata; otherwise it stays a symbolic slot we preserve.
    # the slot keeps its content-derived name under the per-job namespace prefix
    if GPUCompiler.supports_relocatable_ir()
        @test occursin(r"jl_sym_var_[0-9a-f]+\"? = external", ir)
    else
        @test occursin(r"jl_sym_var_[0-9a-f]+\"? = external", ir) || occursin("inttoptr", ir)
    end
    @test !occursin("@\"jl_sym#", ir)
end

@testset "DWARF version" begin
    # Julia links the globals for looking up C functions from a module of its own, which
    # declares its DWARF version. That must not conflict with the target's.
    mod = @eval module $(gensym())
        kernel() = (ccall(:external_function, Cvoid, ()); return)
    end
    ir = @test_logs min_level=Base.CoreLogging.Warn sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{}; backend, dump_module=true, validate=false)
    end
    @test only(eachmatch(r"!\"Dwarf Version\", i32 (\d+)", ir))[1] == "2"
end

@testset "Julia value global names" begin
    # Julia's external codegen can name the declaration for this Symbol with `#`.
    # The final PTX path must see the sanitized Julia value global, not the original
    # declaration name rejected by NVPTX.
    mod = @eval module $(gensym())
        const unusual_symbol = Symbol("value#global")
        kernel(name::Symbol) = (name === unusual_symbol; return)
    end
    @test PTX.code_execution(mod.kernel, Tuple{Symbol}; backend) !== nothing
end

@testset "boxed Bool singleton relocation" begin
    @static if VERSION >= v"1.14.0-DEV.1348"
        mod = @eval module $(gensym())
            @noinline produce_true(cond::Bool, a::Int32) = cond ? a : true
            @noinline produce_false(cond::Bool, a::Int32) = cond ? a : false
            function consume_true(cond::Bool, a::Int32)
                x = produce_true(cond, a)
                x isa Bool && x && return Int32(1)
                return Int32(0)
            end
            function consume_false(cond::Bool, a::Int32)
                x = produce_false(cond, a)
                x isa Bool && !x && return Int32(1)
                return Int32(0)
            end
        end

        for (f, name) in ((mod.consume_true, "jl_true"),
                          (mod.consume_false, "jl_false"))
            ir = sprint(io->PTX.code_llvm(io, f, Tuple{Bool, Int32};
                                          backend, dump_module=true))
            @test occursin("@$(name)_box = private unnamed_addr constant", ir)
            @test !occursin("@$name = external", ir)
            @test !occursin("inttoptr", ir)
        end
    end
end

@testset "boxed header relocation" begin
    mod = @eval module $(gensym())
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
        function consume(cond::Bool, value::Int32)
            x = produce(cond, value)
            x isa Float64 && return x
            return 0.0
        end
    end
    # `patch=true` keeps the interior header relocation symbolic (externally_initialized).
    ir = sprint(io->PTX.code_llvm(io, mod.consume, Tuple{Bool,Int32};
                                  backend, dump_module=true, patch=true))
    # As with Symbol literals above, Julia embeds the type pointer when it can't emit
    # relocatable global metadata; otherwise GPUCompiler represents it as a relocation.
    if GPUCompiler.supports_relocatable_ir()
        @test occursin(r"@[A-Za-z0-9_]+_box = externally_initialized global", ir)
    else
        @test occursin(r"@[A-Za-z0-9_]+_box = externally_initialized global", ir) ||
              occursin("inttoptr", ir)
    end
end

@testset "type tag loads" begin
    # Julia reads type tags with volatile atomic loads, which are meaningless without a GC
    # and used to keep dead loads of boxed constants alive (JuliaGPU/CUDA.jl#3694)
    mod = @eval module $(gensym())
        function mixed_ifelse(y, x)
            unsafe_store!(y, ifelse(unsafe_load(x) > 0.5, 1.0, 2))
            return
        end
        function live_tag(y, x)
            unsafe_store!(y, unsafe_load(x) isa Float64 ? 1.0 : 2.0)
            return
        end
        function exchange(dst, src)
            unsafe_store!(dst, unsafe_load(src, :unordered), :unordered)
            return
        end
    end

    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}mixed_ifelse"
        @check_not "load atomic"
        @check_not "load volatile"
        PTX.code_llvm(mod.mixed_ifelse, Tuple{Ptr{Float64},Ptr{Float64}}; backend,
                      kernel=true)
    end
    @test @filecheck begin
        @check ".entry {{.*}}mixed_ifelse"
        PTX.code_native(mod.mixed_ifelse, Tuple{Ptr{Float64},Ptr{Float64}}; backend,
                        kernel=true)
    end

    # a tag that is needed is read with a plain load
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}live_tag"
        @check_not "load atomic"
        @check "load i64"
        @check_not "load atomic"
        PTX.code_llvm(mod.live_tag, Tuple{Ptr{Float64},Ptr{Any}}; backend, kernel=true)
    end

    # user atomics are not affected
    @test @filecheck begin
        @check "load atomic i64{{.*}} unordered"
        @check "store atomic i64{{.*}} unordered"
        PTX.code_llvm(mod.exchange, Tuple{Ptr{Int},Ptr{Int}}; backend, kernel=true)
    end
end

@testset "kernel functions" begin
@testset "kernel argument attributes" begin
    mod = @eval module $(gensym())
        kernel(x) = return

        struct Aggregate
            x::Int
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_same cond=typed_ptrs "({{({ i64 }|\\[1 x i64\\])}}*"
        @check_same cond=opaque_ptrs "(ptr"
        PTX.code_llvm(mod.kernel, Tuple{mod.Aggregate}; backend)
    end

    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernel9Aggregate"
        @check_not cond=typed_ptrs "*"
        @check_not cond=opaque_ptrs "ptr"
        PTX.code_llvm(mod.kernel, Tuple{mod.Aggregate}; backend, kernel=true)
    end
end

@testset "aggregate kernel arguments" begin
    mod = @eval module $(gensym())
        const T = NTuple{64,Float32}
        index(t::T, i::Int, out::Ptr{Float32}) = (unsafe_store!(out, @inbounds t[i]); return)
        index2(a::T, b::T, i::Int, j::Int, out::Ptr{Float32}) =
            (unsafe_store!(out, @inbounds a[i] + b[j]); return)

        @noinline child(t, i) = @inbounds t[i]
        noinline(t::T, i::Int, out::Ptr{Float32}) = (unsafe_store!(out, child(t, i)); return)

        # with padding
        struct Padded
            flag::Bool
            values::NTuple{16,Float64}
        end
        padded(p::Padded, i::Int, out::Ptr{Float64}) =
            (unsafe_store!(out, p.flag ? @inbounds(p.values[i]) : 0.0); return)

        struct Buffer
            ptr::Core.LLVMPtr{Float32,1}
            len::Int
        end

        # choosing between arguments (#92)
        function choose(a::Buffer, b::Buffer, first::Bool, i::Int)
            buf = first ? a : b
            unsafe_store!(buf.ptr, 0f0, i)
            return
        end

        # swapping arguments in a loop
        function pingpong(a::Buffer, b::Buffer, n::Int, i::Int)
            src, dst = a, b
            for _ in 1:n
                unsafe_store!(dst.ptr, unsafe_load(src.ptr, i) * 2f0, i)
                src, dst = dst, src
            end
            return
        end
    end
    tt = Tuple{mod.T,Int,Ptr{Float32}}

    if :NVPTX in LLVM.backends()
        # indexing an argument dynamically reads it in place, without copying it to the
        # stack (JuliaGPU/CUDA.jl#215)
        @test @filecheck begin
            @check_label ".entry _Z5index"
            @check_not ".local"
            @check "ld.param.{{.*}}[%rd"
            @check_not ".local"
            PTX.code_native(mod.index, tt; backend, kernel=true)
        end
        @test @filecheck begin
            @check_label ".entry _Z6index2"
            @check_not ".local"
            PTX.code_native(mod.index2, Tuple{mod.T,mod.T,Int,Int,Ptr{Float32}}; backend,
                            kernel=true)
        end
        @test @filecheck begin
            @check_label ".entry _Z6padded"
            @check_not ".local"
            PTX.code_native(mod.padded, Tuple{mod.Padded,Int,Ptr{Float64}}; backend,
                            kernel=true)
        end

        # functions that aren't inlined get a pointer to the argument (with PTX ISA 7.7+)
        @test @filecheck begin
            @check_label ".entry _Z8noinline"
            @check_not ".local"
            @check "cvta.param"
            @check_not ".local"
            @check "call{{.*}}child"
            PTX.code_native(mod.noinline, tt; backend, kernel=true, ptx=v"7.8",
                            dump_module=true)
        end

        # arguments that are chosen between or swapped aren't copied to the stack either
        for (f, tt) in ((mod.choose, Tuple{mod.Buffer,mod.Buffer,Bool,Int}),
                        (mod.pingpong, Tuple{mod.Buffer,mod.Buffer,Int,Int}))
            @test @filecheck begin
                @check_not ".local"
                PTX.code_native(f, tt; backend, kernel=true)
            end
        end
    end
end

@testset "argument alias scopes" begin
    mod = @eval module $(gensym())
        struct Buffer
            ptr::Core.LLVMPtr{Float32,1}
            len::Int
        end
        struct GenericBuffer
            ptr::Core.LLVMPtr{Float32,0}
            len::Int
        end
        struct BigBundle
            y::Buffer
            x::Buffer
            z::Buffer
            pad::NTuple{32, Int64}
        end
        function kernel(y::Buffer, x::Buffer)
            unsafe_store!(y.ptr, 1f0)
            v = unsafe_load(x.ptr)
            unsafe_store!(y.ptr, v + 1f0)
            return
        end
        function kernel3(y::Buffer, x::Buffer, z::Buffer)
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + unsafe_load(z.ptr, 1, Val(4)), 1, Val(4))
            return
        end
        function kernel_bundle(b::BigBundle)
            unsafe_store!(b.y.ptr, unsafe_load(b.x.ptr, 1, Val(4)) + unsafe_load(b.z.ptr, 1, Val(4)), 1, Val(4))
            return
        end
        function kernel_checked(y::Buffer, x::Buffer, cond::Bool)
            cond && throw(BoundsError())
            unsafe_store!(y.ptr, unsafe_load(x.ptr) + 1f0)
            return
        end
        @noinline function parameterized_throw(v::Float32)
            throw(DomainError(v))
        end
        function kernel_param_throw(y::Buffer, x::Buffer, cond::Bool)
            v = unsafe_load(x.ptr, 1, Val(4))
            cond && parameterized_throw(v)
            unsafe_store!(y.ptr, v + 1f0, 1, Val(4))
            return
        end
        @noinline function opaque_global_write()
            unsafe_store!(reinterpret(Core.LLVMPtr{Float32,1}, UInt(0x1000)), 1f0)
            return
        end
        function kernel_untracked_write(y::Buffer, x::Buffer, cond::Bool)
            cond && opaque_global_write()
            unsafe_store!(y.ptr, unsafe_load(x.ptr) + 1f0)
            return
        end
        @noinline function helper_ptr_write(p::Core.LLVMPtr{Float32,1})
            unsafe_store!(p, 1f0)
            return
        end
        function kernel_param_write(y::Buffer, x::Buffer, p::Core.LLVMPtr{Float32,1}, cond::Bool)
            cond && helper_ptr_write(p)
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
            return
        end
        function kernel_generic_untracked_as1(y::GenericBuffer, x::GenericBuffer,
                                              p::Core.LLVMPtr{Float32,1})
            unsafe_store!(p, 1f0)
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
            return
        end
        fence_acquire() = Base.llvmcall("""
            fence acquire
            ret void""", Nothing, Tuple{})
        atomic_load_acquire(p::Core.LLVMPtr{Float32,1}) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to float addrspace(1)*
            %v = load atomic float, float addrspace(1)* %p acquire, align 4
            ret float %v""", Float32, Tuple{Core.LLVMPtr{Float32,1}}, p)
        volatile_load(p::Core.LLVMPtr{Float32,1}) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to float addrspace(1)*
            %v = load volatile float, float addrspace(1)* %p, align 4
            ret float %v""", Float32, Tuple{Core.LLVMPtr{Float32,1}}, p)
        atomic_rmw_acquire(p::Core.LLVMPtr{Float32,1}) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
            %v = atomicrmw xchg i32 addrspace(1)* %p, i32 1 acquire, align 4
            ret i32 %v""", Int32, Tuple{Core.LLVMPtr{Float32,1}}, p)
        atomic_rmw_monotonic(p::Core.LLVMPtr{Float32,1}) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
            %v = atomicrmw add i32 addrspace(1)* %p, i32 1 monotonic, align 4
            ret i32 %v""", Int32, Tuple{Core.LLVMPtr{Float32,1}}, p)
        atomic_cmpxchg_acquire(p::Core.LLVMPtr{Float32,1}) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
            %r = cmpxchg i32 addrspace(1)* %p, i32 0, i32 1 acquire acquire
            %v = extractvalue { i32, i1 } %r, 0
            ret i32 %v""", Int32, Tuple{Core.LLVMPtr{Float32,1}}, p)
        function kernel_fence(y::Buffer, x::Buffer)
            fence_acquire()
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
            return
        end
        function kernel_atomic_load(y::Buffer, x::Buffer)
            v = atomic_load_acquire(y.ptr)
            unsafe_store!(y.ptr, v + unsafe_load(x.ptr, 1, Val(4)), 1, Val(4))
            return
        end
        function kernel_volatile_load(y::Buffer, x::Buffer)
            v = volatile_load(y.ptr)
            unsafe_store!(y.ptr, v + unsafe_load(x.ptr, 1, Val(4)), 1, Val(4))
            return
        end
        function kernel_atomic_rmw_acquire(y::Buffer, x::Buffer)
            atomic_rmw_acquire(y.ptr)
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
            return
        end
        function kernel_atomic_rmw_monotonic(y::Buffer, x::Buffer)
            atomic_rmw_monotonic(y.ptr)
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
            return
        end
        function kernel_atomic_cmpxchg_acquire(y::Buffer, x::Buffer)
            atomic_cmpxchg_acquire(y.ptr)
            unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
            return
        end
        if $(LLVM.version() >= v"16")
            inaccessible_side_effect() = Base.llvmcall(("""
                declare void @test_inaccessible_mem() memory(inaccessiblemem: readwrite)
                define void @entry() {
                    call void @test_inaccessible_mem()
                    ret void
                }""", "entry"), Nothing, Tuple{})
            other_mem_write() = Base.llvmcall(("""
                declare void @test_other_mem_write() memory(other: write)
                define void @entry() {
                    call void @test_other_mem_write()
                    ret void
                }""", "entry"), Nothing, Tuple{})
            function kernel_inaccessible_call(y::Buffer, x::Buffer)
                inaccessible_side_effect()
                unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
                return
            end
            function kernel_other_write_call(y::Buffer, x::Buffer)
                other_mem_write()
                unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
                return
            end
        end
        if $(LLVM.version() >= v"22")
            target_mem0_write() = Base.llvmcall(("""
                declare void @test_target_mem0_write() memory(target_mem0: write)
                define void @entry() {
                    call void @test_target_mem0_write()
                    ret void
                }""", "entry"), Nothing, Tuple{})
            function kernel_target_mem0_write(y::Buffer, x::Buffer)
                target_mem0_write()
                unsafe_store!(y.ptr, unsafe_load(x.ptr, 1, Val(4)) + 1f0, 1, Val(4))
                return
            end
        end
    end
    tt = Tuple{mod.Buffer, mod.Buffer}
    tt3 = Tuple{mod.Buffer, mod.Buffer, mod.Buffer}
    has_asm = :NVPTX in LLVM.backends() || backend === :nvvm

    # without alias information, the load of `x` may observe the first store to `y`
    @test @filecheck begin
        @check "store float 1.000000e+00"
        @check "load float"
        @check_not "!alias.scope"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, raw=true)
    end

    # with `y` and `x` in different classes, the first store is dead
    disjoint = [(2, 0, 1), (3, 0, 2)]
    @test @filecheck begin
        @check_not "store float 1.000000e+00"
        @check "load float{{.*}} !alias.scope [[X:![0-9]+]], !noalias [[Y:![0-9]+]]"
        @check_not "!invariant.load"
        @check "store float{{.*}} !alias.scope [[Y]], !noalias [[X]]"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, raw=true, alias_classes=disjoint)
    end

    # arguments in the same class get no information
    @test @filecheck begin
        @check "store float 1.000000e+00"
        @check_not "!alias.scope"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, raw=true,
                      alias_classes=[(2, 0, 1), (3, 0, 1)])
    end

    # `x` is never written, so its loads are invariant and become non-coherent
    @test @filecheck begin
        @check "load float{{.*}} !invariant.load"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, raw=true, alias_classes=disjoint,
                      invariant_loads=true)
    end
    if has_asm
        @test @filecheck begin
            @check "ld.global.nc"
            PTX.code_native(mod.kernel, tt; backend, kernel=true, alias_classes=disjoint,
                            invariant_loads=true)
        end
    end

    # per-class invariant_loads marks only the requested unwritten class(es)
    disjoint3 = [(2, 0, 1), (3, 0, 2), (4, 0, 3)]
    ir_sel = sprint(io -> PTX.code_llvm(io, mod.kernel3, tt3; backend, kernel=true, raw=true,
                                        alias_classes=disjoint3, invariant_loads=[3]))
    @test length(collect(eachmatch(r"\bload float\b", ir_sel))) == 2
    @test length(collect(eachmatch(r"!invariant\.load", ir_sel))) == 1
    if has_asm
        ptx_sel = sprint(io -> PTX.code_native(io, mod.kernel3, tt3; backend, kernel=true,
                                               alias_classes=disjoint3, invariant_loads=[3]))
        @test length(collect(eachmatch(r"ld\.global\.nc\.", ptx_sel))) == 1
        @test length(collect(eachmatch(r"ld\.global\.(?!nc\.)", ptx_sel))) == 1
    end

    # empty invariant_loads collection disables !invariant.load
    ir_empty = sprint(io -> PTX.code_llvm(io, mod.kernel3, tt3; backend, kernel=true, raw=true,
                                          alias_classes=disjoint3, invariant_loads=Int[]))
    @test !occursin("!invariant.load", ir_empty)

    # soundness: a requested class that is written by the kernel must not become invariant
    aliased_yz = [(2, 0, 1), (3, 0, 2), (4, 0, 1)]
    ir_written = sprint(io -> PTX.code_llvm(io, mod.kernel3, tt3; backend, kernel=true, raw=true,
                                            alias_classes=aliased_yz, invariant_loads=[1]))
    @test !occursin("!invariant.load", ir_written)
    if has_asm
        ptx_written = sprint(io -> PTX.code_native(io, mod.kernel3, tt3; backend, kernel=true,
                                                   alias_classes=aliased_yz, invariant_loads=[1]))
        @test !occursin("ld.global.nc", ptx_written)
    end

    # cold exception thunks (both legacy report_exception and uses_exception_sites)
    # and TLS/pgcstack calls do not suppress invariant loads
    tt_checked = Tuple{mod.Buffer, mod.Buffer, Bool}
    for exception_sites in (false, true)
        ir_checked = sprint(io -> PTX.code_llvm(io, mod.kernel_checked, tt_checked; backend,
                                                kernel=true, raw=true, exception_sites,
                                                alias_classes=disjoint, invariant_loads=[2]))
        @test occursin("!invariant.load", ir_checked)
        ir_param_throw = sprint(io -> PTX.code_llvm(io, mod.kernel_param_throw, tt_checked; backend,
                                                    kernel=true, raw=true, exception_sites,
                                                    alias_classes=disjoint, invariant_loads=[2]))
        @test occursin("!invariant.load", ir_param_throw)
        if has_asm
            ptx_checked = sprint(io -> PTX.code_native(io, mod.kernel_checked, tt_checked; backend,
                                                       kernel=true, exception_sites,
                                                       alias_classes=disjoint, invariant_loads=[2]))
            @test occursin("ld.global.nc", ptx_checked)
            ptx_param_throw = sprint(io -> PTX.code_native(io, mod.kernel_param_throw, tt_checked;
                                                           backend, kernel=true, exception_sites,
                                                           alias_classes=disjoint,
                                                           invariant_loads=[2]))
            @test occursin("ld.global.nc", ptx_param_throw)
        end
    end

    # MemoryEffects check (LLVM 16+ `memory(...)` attribute; LLVM 22+ `target_mem0`)
    if LLVM.version() >= v"16"
        ir_inacc = sprint(io -> PTX.code_llvm(io, mod.kernel_inaccessible_call, tt; backend,
                                              kernel=true, raw=true, validate=false,
                                              alias_classes=disjoint, invariant_loads=[2]))
        @test occursin("!invariant.load", ir_inacc)
        ir_other = sprint(io -> PTX.code_llvm(io, mod.kernel_other_write_call, tt; backend,
                                              kernel=true, raw=true, validate=false,
                                              alias_classes=disjoint, invariant_loads=[2]))
        @test !occursin("!invariant.load", ir_other)
    end
    if LLVM.version() >= v"22"
        ir_tmem0 = sprint(io -> PTX.code_llvm(io, mod.kernel_target_mem0_write, tt; backend,
                                              kernel=true, raw=true, validate=false,
                                              alias_classes=disjoint, invariant_loads=[2]))
        @test !occursin("!invariant.load", ir_tmem0)
    end

    # soundness: cross-CTA synchronization (fences, atomic/volatile loads, acquiring atomics)
    # suppresses !invariant.load across all classes, while monotonic RMW only writes its class
    for fn in (mod.kernel_fence, mod.kernel_atomic_load, mod.kernel_volatile_load,
               mod.kernel_atomic_rmw_acquire, mod.kernel_atomic_cmpxchg_acquire)
        ir_sync = sprint(io -> PTX.code_llvm(io, fn, tt; backend, kernel=true, raw=true,
                                             alias_classes=disjoint, invariant_loads=[2]))
        @test !occursin("!invariant.load", ir_sync)
    end
    ir_mono = sprint(io -> PTX.code_llvm(io, mod.kernel_atomic_rmw_monotonic, tt; backend,
                                         kernel=true, raw=true,
                                         alias_classes=disjoint, invariant_loads=[2]))
    @test occursin("!invariant.load", ir_mono)

    # kernel_param_budget spilled aggregate still preserves alias scopes and selective invariant loads
    bundle_classes = [
        (2, Int(fieldoffset(mod.BigBundle, 1)), 1),
        (2, Int(fieldoffset(mod.BigBundle, 2)), 2),
        (2, Int(fieldoffset(mod.BigBundle, 3)), 3),
    ]
    ir_spill = sprint(io -> PTX.code_llvm(io, mod.kernel_bundle, Tuple{mod.BigBundle}; backend,
                                          kernel=true, raw=true, kernel_param_budget=64,
                                          alias_classes=bundle_classes, invariant_loads=[3]))
    @test occursin("!alias.scope", ir_spill)
    @test occursin("!noalias", ir_spill)
    @test length(collect(eachmatch(r"\bload float,[^\n]*!invariant\.load", ir_spill))) == 1
    if has_asm
        ptx_spill = sprint(io -> PTX.code_native(io, mod.kernel_bundle, Tuple{mod.BigBundle};
                                                 backend, kernel=true, kernel_param_budget=64,
                                                 alias_classes=bundle_classes, invariant_loads=[3]))
        @test length(collect(eachmatch(r"ld\.global\.nc\.(?:f32|b32)\b", ptx_spill))) == 1
        @test length(collect(eachmatch(r"ld\.global\.(?:f32|b32)\b", ptx_spill))) == 1
    end

    # soundness: an untracked global store inside a parameterless helper suppresses invariant loads
    ir_untracked = sprint(io -> PTX.code_llvm(io, mod.kernel_untracked_write, tt_checked; backend,
                                              kernel=true, raw=true, dump_module=true,
                                              alias_classes=disjoint, invariant_loads=[2]))
    @test !occursin("ijl_apply_generic", ir_untracked)
    @test occursin("store float 1.000000e+00", ir_untracked)
    @test !occursin("!invariant.load", ir_untracked)

    # soundness: a parameterized helper writing through a pointer argument suppresses invariant loads
    tt_param_write = Tuple{mod.Buffer, mod.Buffer, Core.LLVMPtr{Float32,1}, Bool}
    ir_param_write = sprint(io -> PTX.code_llvm(io, mod.kernel_param_write, tt_param_write; backend,
                                                kernel=true, raw=true, dump_module=true,
                                                alias_classes=disjoint, invariant_loads=[2]))
    @test !occursin("ijl_apply_generic", ir_param_write)
    @test occursin("store float 1.000000e+00", ir_param_write)
    @test !occursin("!invariant.load", ir_param_write)

    # soundness: generic address space (AS 0) tagged accesses may alias an untracked AS 1 write
    tt_generic = Tuple{mod.GenericBuffer, mod.GenericBuffer, Core.LLVMPtr{Float32,1}}
    ir_generic = sprint(io -> PTX.code_llvm(io, mod.kernel_generic_untracked_as1, tt_generic;
                                            backend, kernel=true, raw=true,
                                            alias_classes=disjoint, invariant_loads=[2]))
    @test !occursin("ijl_apply_generic", ir_generic)
    @test !occursin("!invariant.load", ir_generic)

    # pure/read-only InlineAsm never poisons write/read attribution, and two-phase
    # ArgumentAliasScopesPass exports write-only streaming & read-only L2::256B scopes
    mod_stream = @eval module $(gensym())
        using Core.Intrinsics: llvmcall
        using LLVM.Interop: unsafe_load, unsafe_store!
        struct Buf
            ptr::Core.LLVMPtr{Float32,1}
        end
        @inline pure_rcp(x::Float32) = llvmcall(
            ("""define float @entry(float %x) {
                    %r = call float asm "rcp.approx.f32 \$0, \$1;", "=f,f"(float %x) #0
                    ret float %r
                }
                attributes #0 = { nounwind memory(none) }""", "entry"),
            Float32, Tuple{Float32}, x)
        function kernel_wo(out::Buf, inp::Buf, i::Int)
            v = unsafe_load(inp.ptr, i, Val(4))
            unsafe_store!(out.ptr, pure_rcp(v), i, Val(4))
            return
        end
        function kernel_rw(out::Buf, inp::Buf, i::Int)
            v = unsafe_load(inp.ptr, i, Val(4)) + unsafe_load(out.ptr, i, Val(4))
            unsafe_store!(out.ptr, v, i, Val(4))
            return
        end
    end
    tt_s = Tuple{mod_stream.Buf, mod_stream.Buf, Int}
    disjoint_s = [(2, 0, 1), (3, 0, 2)]
    ir_wo = sprint(io -> PTX.code_llvm(io, mod_stream.kernel_wo, tt_s; backend,
                                       kernel=true, raw=true, dump_module=true,
                                       alias_classes=disjoint_s, invariant_loads=true,
                                       streaming_stores=true, l2_256b_loads=true))
    @test occursin("!invariant.load", ir_wo)
    @test occursin("!nontemporal", ir_wo)
    @test occursin("!gpu.writeonly_streaming_scopes", ir_wo)
    @test occursin("!gpu.readonly_l2_256b_scopes", ir_wo)

    # read-write output class must NOT be exported as write-only streaming
    ir_rw = sprint(io -> PTX.code_llvm(io, mod_stream.kernel_rw, tt_s; backend,
                                       kernel=true, raw=true, dump_module=true,
                                       alias_classes=disjoint_s, invariant_loads=true,
                                       streaming_stores=true, l2_256b_loads=true))
    @test occursin("!invariant.load", ir_rw)
    @test !occursin("!nontemporal", ir_rw)
    @test !occursin("!gpu.writeonly_streaming_scopes", ir_rw)

    # FreezeInst unwrapping in aggregate_origin
    LLVM.Context() do ctx
        pty = GPUCompiler.supports_typed_pointers(ctx) ? "float addrspace(1)*" : "ptr addrspace(1)"
        ir = """
        define void @f({ $pty, $pty } %agg) {
        entry:
            %fr = freeze { $pty, $pty } %agg
            %p1 = extractvalue { $pty, $pty } %fr, 0
            %p2 = extractvalue { $pty, $pty } %fr, 1
            %v = load float, $pty %p2, align 4
            store float %v, $pty %p1, align 4
            ret void
        }
        """
        m = parse(LLVM.Module, ir)
        f = m.functions["f"]
        p = first(f.parameters)
        o = GPUCompiler.ArgumentOrigins(m.datalayout, Dict(p => 1), Dict{LLVM.Value,Any}())
        insts = collect(first(f.blocks).instructions)
        p1_inst = insts[2]
        p2_inst = insts[3]
        @test GPUCompiler.aggregate_origin(o, p1_inst) == (1, 0)
        @test GPUCompiler.aggregate_origin(o, p2_inst) == (1, sizeof(Ptr{Cvoid}))
        dispose(m)
    end

    # inline_helpers=true enables cgscc(inline) + ADCEPass cleanly
    @test hash(PTXCompilerTarget(cap=v"9.0", inline_helpers=false)) !=
          hash(PTXCompilerTarget(cap=v"9.0", inline_helpers=true))
    ir_inline = sprint(io -> PTX.code_llvm(io, mod_stream.kernel_wo, tt_s; backend,
                                           kernel=true, raw=true, inline_helpers=true,
                                           alias_classes=disjoint_s, invariant_loads=true))
    @test occursin("!invariant.load", ir_inline)
end

@testset "inlining functions with reference arguments" begin
    # Julia marks the loads of `pick` as reads of constant memory (JuliaLang/julia#44285). Once `pick` is
    # inlined, they read a stack slot of the kernel, and have to see what the kernel stored there.
    mod = @eval module $(gensym())
        pick(xs, j) = @inbounds xs[j]
        function kernel(p, i, j)
            xs = (i, 2i, i + 7)
            unsafe_store!(p, @noinline pick(xs, j))
            return
        end
    end
    tt = Tuple{Core.LLVMPtr{Int,1},Int,Int}

    # inlined by our pipeline
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernel"
        @check_not "call"
        @check_count 3 "store i64"
        @check "[[X:%.+]] = load i64"
        @check "store i64 [[X]]"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, dump_module=true, inline_helpers=true)
    end

    # inlined by libNVVM; the LLVM back-end keeps the call
    if backend === :nvvm
        @test @filecheck begin
            @check_label ".entry _Z6kernel"
            @check_not "call"
            @check_count 3 "st.local.b64"
            @check "ld.local.b64"
            PTX.code_native(mod.kernel, tt; backend, kernel=true, dump_module=true)
        end
    end

    # a function that LLVM has to inline
    job, _ = PTX.create_job(mod.kernel, tt; backend, kernel=true)
    Context(; opaque_pointers=true) do ctx
        m = parse(LLVM.Module, """
            target datalayout = "$(GPUCompiler.llvm_datalayout(job.config.target))"
            define internal i64 @pick(ptr addrspace(11) %xs, i64 %j) alwaysinline {
              %p = getelementptr i64, ptr addrspace(11) %xs, i64 %j
              %x = load i64, ptr addrspace(11) %p, !tbaa !0, !invariant.load !3, !alias.scope !4, !noalias !5
              ret i64 %x
            }
            define i64 @f(i64 %a, i64 %b, i64 %j) {
              %xs = alloca [2 x i64]
              %p = getelementptr i64, ptr %xs, i64 1
              store i64 %a, ptr %xs, !tbaa !8, !alias.scope !5, !noalias !4
              store i64 %b, ptr %p, !tbaa !8, !alias.scope !5, !noalias !4
              %c = addrspacecast ptr %xs to ptr addrspace(11)
              %x = call i64 @pick(ptr addrspace(11) %c, i64 %j)
              ret i64 %x
            }
            !0 = !{!1, !1, i64 0, i64 1}
            !1 = !{!"jtbaa_const", !2, i64 0}
            !2 = !{!"jtbaa"}
            !3 = !{}
            !4 = !{!6}
            !5 = !{!7}
            !6 = !{!"jnoalias_const", !2}
            !7 = !{!"jnoalias_stack", !2}
            !8 = !{!9, !9, i64 0}
            !9 = !{!"jtbaa_stack", !2, i64 0}
            """)
        GPUCompiler.optimize!(job, m, GPUCompiler.Relocations())
        insts = collect(only(m.functions["f"].blocks).instructions)
        @test count(inst -> inst isa LLVM.StoreInst, insts) == 2
        @test only(last(insts).operands) isa LLVM.LoadInst
        dispose(m)
    end

    # the metadata stays in the entry point, and on pointers that are passed by value
    Context(; opaque_pointers=true) do ctx
        m = parse(LLVM.Module, """
            define i64 @f(ptr addrspace(11) %x, ptr addrspace(1) %y) {
              %a = load i64, ptr addrspace(11) %x, !invariant.load !0
              %b = load i64, ptr addrspace(1) %y, !invariant.load !0
              %c = add i64 %a, %b
              ret i64 %c
            }
            !0 = !{}
            """)
        loads = [inst for inst in only(m.functions["f"].blocks).instructions if inst isa LLVM.LoadInst]
        is_invariant() = [haskey(inst.metadata, LLVM.MD_invariant_load) for inst in loads]
        @test !GPUCompiler.strip_reference_argument_metadata!(m, "f")
        @test is_invariant() == [true, true]
        @test GPUCompiler.strip_reference_argument_metadata!(m, "kernel")
        @test is_invariant() == [false, true]
        dispose(m)
    end
end

@testset "calling convention" begin
    @test @filecheck PTX.code_llvm(Tuple{}; backend, dump_module=true) do
        @check_not "ptx_kernel"
        return
    end
    @test @filecheck PTX.code_llvm(Tuple{}; backend, dump_module=true, kernel=true) do
        @check "ptx_kernel"
        return
    end
end

@testset "kernel state" begin
    # state should be passed by value to kernel functions

    mod = @eval module $(gensym())
        kernel() = return
    end

    @test @filecheck begin
        @check "@{{(julia|j)_kernel[0-9_]*}}()"
        PTX.code_llvm(mod.kernel, Tuple{}; backend)
    end

    @test @filecheck begin
        @check "@_Z6kernel([1 x i64] %state)"
        PTX.code_llvm(mod.kernel, Tuple{}; backend, kernel=true)
    end

    # state should only passed to device functions that use it

    mod = @eval module $(gensym())
        @noinline child1(ptr) = unsafe_load(ptr)
        @noinline function child2()
            data = $PTX.kernel_state().data
            ptr = reinterpret(Ptr{Int}, data)
            unsafe_load(ptr)
        end

        function kernel(ptr)
            unsafe_store!(ptr, child1(ptr) + child2())
            return
        end
    end

    # kernel should take state argument before all else
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernelP5Int64([1 x i64] %state"
        @check_not "julia.gpu.state_getter"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int64}}; backend, kernel=true, dump_module=true)
    end
    # child1 doesn't use the state
    @test @filecheck begin
        @check_label "define{{.*}} i64 @{{(julia|j)_child1_[0-9]+}}"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int64}}; backend, kernel=true, dump_module=true)
    end
    # child2 does
    @test @filecheck begin
        @check_label "define{{.*}} i64 @{{(julia|j)_child2_[0-9]+}}"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int64}}; backend, kernel=true, dump_module=true)
    end
end

@testset "kernel parameter budget" begin
    mod = @eval module $(gensym())
        const T = NTuple{64,Float32}

        # indexes the argument dynamically, which by value needs a local copy
        function kernel(t::T, i::Int, out::Ptr{Float32})
            unsafe_store!(out, @inbounds t[i])
            return
        end

        # copies the argument
        copy(t::T, out::Ptr{T}) = (unsafe_store!(out, t); return)

        # a ghost argument before the large one
        ghost(::Val, t::T, i::Int, out::Ptr{Float32}) = kernel(t, i, out)

        @noinline child(t, i) = @inbounds t[i]
        function noinline(t::T, i::Int, out::Ptr{Float32})
            unsafe_store!(out, child(t, i))
            return
        end

        # Julia checks the address of a field it loads in a loop against null
        struct Vec
            ptr::Core.LLVMPtr{Int,1}
            len::Int
        end
        Base.length(v::Vec) = v.len
        Base.getindex(v::Vec, i::Int) = unsafe_load(v.ptr, i)
        struct Segments
            offsets::Vec
            pad::NTuple{40,Int}
        end
        function search(s::Segments, i::Int, out::Ptr{Int})
            lo, hi = 1, length(s.offsets)
            @inbounds while lo < hi
                mid = (lo + hi) >> 1
                s.offsets[mid] < i ? (lo = mid + 1) : (hi = mid)
            end
            unsafe_store!(out, lo)
            return
        end
    end
    (; ParamSpillPlan, SpilledParam, ParamBudgetError) = GPUCompiler
    T = mod.T
    # (Julia 1.10 and 1.11 emit bounds checks for `@inbounds` tuple indexing, which the test
    # runtime can't report)
    plan(f, tt; kwargs...) =
        PTX.code_execution(f, tt; backend, validate=false, kwargs...)[2].param_spill

    # with the 8-byte kernel state, the parameters take 8 + 256 + 8 + 8 bytes
    tt = Tuple{T,Int,Ptr{Float32}}
    @test plan(mod.kernel, tt) === nothing
    @test plan(mod.kernel, tt; kernel_param_budget=280) ==
          ParamSpillPlan(SpilledParam[], 280)
    @test plan(mod.kernel, tt; kernel_param_budget=279) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 32)

    # the parameter becomes a global pointer, loaded from without a local copy
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernel"
        @check_same cond=opaque_ptrs "ptr addrspace(1) {{.*}}readonly align 4 {{.*}}dereferenceable(256)"
        @check_same cond=typed_ptrs "[64 x float] addrspace(1)* {{.*}}readonly align 4 {{.*}}dereferenceable(256)"
        @check_not "alloca"
        @check "load {{.*}}addrspace(1)"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, kernel_param_budget=279)
    end
    if :NVPTX in LLVM.backends()
        @test @filecheck begin
            @check_not ".local"
            @check "ld.global"
            PTX.code_native(mod.kernel, tt; backend, kernel=true, kernel_param_budget=279)
        end
    end

    # the argument keeps its debug location (which Julia only emits when running with -g2)
    if LLVM.version() >= v"18" && Base.JLOptions().debug_level >= 2
        @test @filecheck begin
            @check "dbg{{.}}declare({{(metadata )?}}ptr addrspace(1) %"
            PTX.code_llvm(mod.kernel, tt; backend, kernel=true, kernel_param_budget=279,
                          target_debuginfo=true, debug_level=2, optimize=false,
                          raw=true, debuginfo=:source)
        end
    end

    # parameters that don't fit even then
    msg = try
        plan(mod.kernel, tt; kernel_param_budget=31)
        ""
    catch err
        @test err isa ParamBudgetError
        @test err.plan == ParamSpillPlan([SpilledParam(2, 256, 4, false)], 32)
        sprint(showerror, err)
    end
    @test occursin("take 32 bytes, which exceeds the limit of 31 bytes", msg)
    @test occursin("kernel state: 8 bytes", msg)
    @test occursin("argument 1 ($T): 8 bytes, a pointer to its 256 bytes in memory", msg)

    # copying the argument reads from the global pointer
    @test plan(mod.copy, Tuple{T,Ptr{T}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 24)
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z4copy"
        @check "call void @llvm.memcpy.p0{{.*}}.p1{{.*}}"
        PTX.code_llvm(mod.copy, Tuple{T,Ptr{T}}; backend, kernel=true, optimize=false,
                      kernel_param_budget=64)
    end

    # positions count arguments that aren't passed
    @test plan(mod.ghost, Tuple{Val{1},T,Int,Ptr{Float32}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(3, 256, 4, false)], 32)

    # the function is an argument too
    t = ntuple(Float32, 64)
    closure = (i, out) -> (unsafe_store!(out, @inbounds t[i]); nothing)
    @test plan(closure, Tuple{Int,Ptr{Float32}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(1, 256, 4, false)], 32)

    # functions that aren't inlined get a generic pointer
    @test plan(mod.noinline, Tuple{T,Int,Ptr{Float32}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 32)
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z8noinline"
        @check "addrspacecast {{.*}}addrspace(1){{.*}} to"
        @check "call {{.*}}@{{(julia|j)_child_[0-9]+}}"
        PTX.code_llvm(mod.noinline, Tuple{T,Int,Ptr{Float32}}; backend, kernel=true,
                      kernel_param_budget=64)
    end

    # comparing the pointer against null
    @test plan(mod.search, Tuple{mod.Segments,Int,Ptr{Int}}; kernel_param_budget=100) ==
          ParamSpillPlan([SpilledParam(2, 336, 8, false)], 32)

    # uses that Julia doesn't emit for immutable arguments
    if opaque_ptrs
        nocapture = LLVM.version() >= v"21" ? "captures(none)" : "nocapture"
        ptx_job, _ = PTX.create_job(mod.kernel, tt; backend, kernel=true)
        spirv_job = CompilerJob(ptx_job.source,
                                CompilerConfig(SPIRVCompilerTarget(), ptx_job.config.params))
        JuliaContext() do ctx
            ir = parse(LLVM.Module, """
                declare void @unknown(ptr)
                declare void @reader(ptr $nocapture readonly)
                declare void @aligned(ptr $nocapture readonly align 16)
                declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

                define void @kernel(ptr $nocapture readonly %ok, ptr readonly %captured,
                                    ptr $nocapture %written, ptr $nocapture readonly %stored,
                                    ptr $nocapture readonly %selected,
                                    ptr $nocapture readonly %compared,
                                    ptr $nocapture readonly %volatile,
                                    ptr $nocapture readonly %called,
                                    ptr $nocapture readonly %passed,
                                    ptr $nocapture readonly %overaligned,
                                    ptr $nocapture readonly %offset,
                                    ptr $nocapture readonly %local,
                                    ptr $nocapture readonly %volcopy,
                                    ptr %out, i1 %cond, i64 %i) {
                  %gep = getelementptr inbounds i8, ptr %ok, i64 8
                  %val = load i64, ptr %gep
                  %null = icmp eq ptr %gep, null
                  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %ok, i64 8, i1 false)
                  store ptr %stored, ptr %out
                  %sel = select i1 %cond, ptr %selected, ptr %out
                  %cmp = icmp ult ptr %compared, %out
                  %vol = load volatile i64, ptr %volatile
                  call void @unknown(ptr %called)
                  call void @reader(ptr %passed)
                  call void @aligned(ptr %overaligned)
                  %wrapped = getelementptr i8, ptr %offset, i64 %i
                  %null2 = icmp eq ptr %wrapped, null
                  %stack = addrspacecast ptr %local to ptr addrspace(5)
                  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %volcopy, i64 8, i1 true)
                  ret void
                }""")
            f = ir.functions["kernel"]
            obstacle(job, i) = GPUCompiler.param_spill_obstacle(job, LLVM.parameters(f)[i], 8)
            @test obstacle(ptx_job, 1) === nothing
            @test obstacle(ptx_job, 2) == "its address may be captured"
            @test obstacle(ptx_job, 3) == "it may be written to"
            @test obstacle(ptx_job, 4) == "its address is used by `store`"
            @test obstacle(ptx_job, 5) == "its address is used by `select`"
            @test obstacle(ptx_job, 6) == "its address is used by `icmp`"
            @test obstacle(ptx_job, 7) == "it is loaded from with a volatile load"
            @test obstacle(ptx_job, 8) ==
                  "it is passed to `unknown`, which may write to it or capture it"
            @test obstacle(ptx_job, 9) === nothing
            @test obstacle(spirv_job, 9) == "it is passed to `reader`"
            @test obstacle(ptx_job, 10) ==
                  "it is passed to `aligned`, which requires a larger alignment"
            # (a GEP that isn't `inbounds` could wrap around to null)
            @test obstacle(ptx_job, 11) == "its address is used by `icmp`"
            @test obstacle(ptx_job, 12) == "its address is cast to address space 5"
            @test obstacle(ptx_job, 13) == "it is passed to `llvm.memcpy.p0.p0.i64`"
            dispose(ir)

            # a copy is written by the kernel, so loads from it lose Julia's metadata for
            # constant memory, also through merged pointers
            ir = parse(LLVM.Module, """
                define void @kernel(ptr %copy, ptr %other, i1 %cond) {
                top:
                  %sel = select i1 %cond, ptr %copy, ptr %other
                  %a = load i64, ptr %sel, !invariant.load !0
                  br i1 %cond, label %l, label %r
                l:
                  br label %r
                r:
                  %phi = phi ptr [ %copy, %top ], [ %other, %l ]
                  %b = load i64, ptr %phi, !invariant.load !0
                  %c = load i64, ptr %other, !invariant.load !0
                  ret void
                }
                !0 = !{}""")
            f = ir.functions["kernel"]
            GPUCompiler.strip_julia_const_region_metadata_from_derived_uses!(
                LLVM.parameters(f)[1])
            loads = Dict(LLVM.name(inst) => inst for bb in LLVM.blocks(f)
                         for inst in LLVM.instructions(bb) if inst isa LLVM.LoadInst)
            @test !haskey(LLVM.metadata(loads["a"]), LLVM.MD_invariant_load)
            @test !haskey(LLVM.metadata(loads["b"]), LLVM.MD_invariant_load)
            @test haskey(LLVM.metadata(loads["c"]), LLVM.MD_invariant_load)
            dispose(ir)
        end
    end
end
end

@testset "Mock Enzyme" begin
    function kernel(a)
        unsafe_store!(a, unsafe_load(a)^2)
        return
    end
    
    function dkernel(a)
        ptr = Enzyme.deferred_codegen(typeof(kernel), Tuple{Ptr{Float64}})
        ccall(ptr, Cvoid, (Ptr{Float64},), a)
        return
    end

    ir = sprint(io->PTX.code_llvm(io, dkernel, Tuple{Ptr{Float64}};
                                  backend, debuginfo=:none, dump_module=true, kernel=true))
    @test !occursin("deferred_codegen", ir)
    @test occursin(r"define internal .*@enzyme_(julia|j)_kernel", ir)
    @test occursin(r"call .*@(julia|j)_kernel", ir)
end

end

############################################################################################
if :NVPTX in LLVM.backends()
@testset "assembly" begin

@testset "boxed Bool singleton relocation" begin
    @static if VERSION >= v"1.14.0-DEV.1348"
        mod = @eval module $(gensym())
            @noinline produce(cond::Bool, a::Int32) = cond ? a : true
            function consume(cond::Bool, a::Int32)
                x = produce(cond, a)
                x isa Bool && x && return Int32(1)
                return Int32(0)
            end
        end
        ptx = sprint(io->PTX.code_native(io, mod.consume, Tuple{Bool, Int32};
                                         backend, dump_module=true))
        @test occursin("jl_true_box", ptx)
        @test !occursin(r"(?m)^\.extern .*\bjl_true\b", ptx)
    end
end

@testset "patchable relocation" begin
    # A patching back-end (like CUDA.jl) keeps relocations symbolic; the patchable box must
    # survive lowering into the generated PTX as a `.global` for the loader to write.
    if GPUCompiler.supports_relocatable_ir()
        mod = @eval module $(gensym())
            @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
            function consume(cond::Bool, value::Int32)
                x = produce(cond, value)
                x isa Float64 && return x
                return 0.0
            end
        end
        ptx = sprint(io->PTX.code_native(io, mod.consume, Tuple{Bool,Int32};
                                         backend, dump_module=true, patch=true))
        @test occursin(r"\.global .*_box", ptx)
    end
end

@testset "dead relocation slot" begin
    # The `InexactError` path references `:trunc`, but the slot's only remaining load is dead
    # once the exception arguments are dropped; it must not be handed to the loader.
    mod = @eval module $(gensym())
        kernel(x::Int) = (Int16(x); return)
    end
    ptx = sprint(io->PTX.code_native(io, mod.kernel, Tuple{Int};
                                     backend, kernel=true, dump_module=true, patch=true))
    @test !occursin("jl_sym_trunc", ptx)
end

@testset "child functions" begin
    # we often test using @noinline child functions, so test whether these survive
    # (despite not having side-effects)

    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i)
        function parent(i)
            child(i)
            return
        end
    end

    # the assembler emits `call.uni` and the callee name on the same line in
    # LLVM 21+, but on separate lines on older releases.
    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_parent[0-9_]*}}"
        @check "call.uni"
        @check_same "{{(julia|j)_child_}}"
        PTX.code_native(mod.parent, Tuple{Int64}; backend)
    end
end

@testset "kernel functions" begin
    mod = @eval module $(gensym())
        import ..sink
        @noinline nonentry(i) = sink(i)
        function entry(i)
            nonentry(i)
            return
        end
    end

    @test @filecheck begin
        @check_not ".visible .func {{(julia|j)_nonentry}}"
        @check_label ".visible .entry _Z5entry5Int64"
        @check "{{(julia|j)_nonentry}}"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, dump_module=true)
    end

@testset "property_annotations" begin
    @test @filecheck begin
        @check_not "maxntid"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true)
    end

    @test @filecheck begin
        @check ".maxntid 42, 1, 1"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, maxthreads=42)
    end

    @test @filecheck begin
        @check ".reqntid 42, 1, 1"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, minthreads=42)
    end

    @test @filecheck begin
        @check ".minnctapersm 42"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, blocks_per_sm=42)
    end

    @test @filecheck begin
        @check ".maxnreg 42"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, maxregs=42)
    end
end
end

@testset "child function reuse" begin
    # bug: depending on a child function from multiple parents resulted in
    #      the child only being present once

    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i)
        function parent1(i)
            child(i)
            return
        end
        function parent2(i)
            child(i+1)
            return
        end
    end

    @test @filecheck begin
        @check ".func {{(julia|j)_child}}"
        PTX.code_native(mod.parent1, Tuple{Int}; backend)
    end

    @test @filecheck begin
        @check ".func {{(julia|j)_child}}"
        PTX.code_native(mod.parent2, Tuple{Int}; backend)
    end
end

@testset "child function reuse bis" begin
    # bug: similar, but slightly different issue as above
    #      in the case of two child functions

    mod = @eval module $(gensym())
        import ..sink
        @noinline child1(i) = sink(i)
        @noinline child2(i) = sink(i+1)
        function parent1(i)
            child1(i) + child2(i)
            return
        end
        function parent2(i)
            child1(i+1) + child2(i+1)
            return
        end
    end

    @test @filecheck begin
        @check_dag ".func {{(julia|j)_child1}}"
        @check_dag ".func {{(julia|j)_child2}}"
        PTX.code_native(mod.parent1, Tuple{Int}; backend)
    end

    @test @filecheck begin
        @check_dag ".func {{(julia|j)_child1}}"
        @check_dag ".func {{(julia|j)_child2}}"
        PTX.code_native(mod.parent2, Tuple{Int}; backend)
    end
end

@testset "indirect sysimg function use" begin
    # issue #9: re-using sysimg functions should force recompilation
    #           (host fldmod1->mod1 throws, so the PTX code shouldn't contain a throw)

    # NOTE: Int32 to test for #49
    mod = @eval module $(gensym())
        function kernel(out)
            wid, lane = fldmod1(unsafe_load(out), Int32(32))
            unsafe_store!(out, wid)
            return
        end
    end

    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_kernel[0-9_]*}}"
        @check_not "jl_throw"
        @check_not "jl_invoke"
        PTX.code_native(mod.kernel, Tuple{Ptr{Int32}}; backend)
    end
end

@testset "LLVM intrinsics" begin
    # issue #13 (a): cannot select trunc
    mod = @eval module $(gensym())
        function kernel(x)
            unsafe_trunc(Int, x)
            return
        end
    end
    PTX.code_native(devnull, mod.kernel, Tuple{Float64}; backend)
    @test "We did not crash!" != ""
end

@testset "exception arguments" begin
    mod = @eval module $(gensym())
        function kernel(a)
            unsafe_store!(a, trunc(Int, unsafe_load(a)))
            return
        end
    end
    PTX.code_native(devnull, mod.kernel, Tuple{Ptr{Float64}}; backend)
    @test "We did not crash!" != ""
end

@testset "runtime functions called by GC lowering" begin
    mod = @eval module $(gensym())
        mutable struct Box
            x::Int
        end
        @noinline value(b) = b.x
        function kernel(p, i)
            unsafe_store!(p, value(Box(i)))
            i == 0 && throw(nothing)
            return
        end
    end
    types = Tuple{Ptr{Int},Int}

    # `gc_pool_alloc` and the reporting functions it calls are linked once, and internalized
    @test @filecheck begin
        @check_not ".visible .func"
        @check ".visible .entry"
        @check_not ".visible .func"
        PTX.code_native(mod.kernel, types; backend, kernel=true, dump_module=true)
    end
end

@testset "runtime functions that allocate" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler

        # a runtime whose `signal_exception` allocates, so needs `gc_pool_alloc` too
        module AllocatingRuntime
            mutable struct Box
                x::Int
            end
            @noinline value(b) = b.x
            function signal_exception()
                unsafe_store!(Ptr{Int}(Int(0xDEADBEEF)), value(Box(42)))
                return
            end
            malloc(sz) = ccall("extern test_malloc", llvmcall, Ptr{Cvoid}, (Csize_t,), sz)
            report_oom(sz) = return
            report_exception(ex) = return
            report_exception_name(ex) = return
            report_exception_frame(idx, func, file, line) = return
        end

        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = AllocatingRuntime

        function kernel(i)
            i == 0 && throw(nothing)
            return
        end
    end

    source = methodinstance(typeof(mod.kernel), Tuple{Int}, Base.get_world_counter())
    target = PTXCompilerTarget(; cap=v"7.0", backend)
    job = CompilerJob(source, CompilerConfig(target, mod.Params(); kernel=true, validate=false))
    @test @filecheck begin
        @check_not "declare {{.*}}@gpu_gc_pool_alloc"
        @check "call {{.*}}@test_malloc"
        @check_not "declare {{.*}}@gpu_gc_pool_alloc"
        GPUCompiler.code_llvm(stdout, job; dump_module=true)
    end
end

@testset "GC and TLS lowering" begin
    mod = @eval module $(gensym())
        import ..sink

        mutable struct PleaseAllocate
            y::Csize_t
        end

        # common pattern in Julia 0.7: outlined throw to avoid a GC frame in the calling code
        @noinline function inner(x)
            sink(x.y)
            nothing
        end

        function kernel(i)
            inner(PleaseAllocate(Csize_t(42)))
            nothing
        end
    end

    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_kernel[0-9_]*}}"
        @check_not "julia.push_gc_frame"
        @check_not "julia.pop_gc_frame"
        @check_not "julia.get_gc_frame_slot"
        @check_not "julia.new_gc_frame"
        @check "gpu_gc_pool_alloc"
        PTX.code_native(mod.kernel, Tuple{Int}; backend)
    end

    # make sure that we can still ellide allocations
    mod = @eval module $(gensym())
        function ref_kernel(ptr, i)
            data = Ref{Int64}()
            data[] = 0
            if i > 1
                data[] = 1
            else
                data[] = 2
            end
            unsafe_store!(ptr, data[], i)
            return nothing
        end
    end

    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_ref_kernel[0-9_]*}}"
        @check_not "gpu_gc_pool_alloc"
        PTX.code_native(mod.ref_kernel, Tuple{Ptr{Int64}, Int}; backend)
    end

    # storing a heap object into a field of another one emits a write barrier
    # (split into object and field-aware variants on Julia 1.14)
    mod = @eval module $(gensym())
        mutable struct Outer
            x::Any
        end

        function store_field(outer, inner)
            outer.x = inner
            nothing
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_store_field_[0-9]+}}"
        @check_not "write_barrier"
        PTX.code_llvm(mod.store_field, Tuple{mod.Outer, Base.RefValue{Int}}; backend)
    end
end

@testset "unknown intrinsics" begin
    # an `llvmcall` of an unknown intrinsic becomes a run-time error in Julia's codegen,
    # which would otherwise be lowered to an ordinary device-side exception
    mod = @eval module $(gensym())
        kernel() = (ccall("llvm.nvvm.nonexistent", llvmcall, Cvoid, ()); return)
    end

    @test_throws_message(InvalidIRError,
                         PTX.code_execution(mod.kernel, Tuple{}; backend)) do msg
        occursin(GPUCompiler.UNKNOWN_INTRINSIC, msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end
end

@testset "kernel constants" begin
    # constants that are only reachable through their host address are rejected
    mod = @eval module $(gensym())
        const ref = Ref(42)
        const vec = [1, 2, 3]
        const pairs = ((:a, 1), (:b, 2), (:c, 3))
        const fmt = (UInt8('%'), UInt8('d'), UInt8(0))
        read_ref(p::Ptr{Int}) = (unsafe_store!(p, ref[]); return)
        print_ref() = (ccall("extern vprintf", llvmcall, Cint, (Any, Any), fmt, ref); return)
        read_vec(p::Ptr{Int}, i::Int) = (unsafe_store!(p, @inbounds vec[i]); return)
        read_pairs(p::Ptr{Int}, i::Int) = (unsafe_store!(p, @inbounds pairs[i][2]); return)
    end
    # Julia 1.10 embeds the addresses itself, without relocation records to check
    cases = ((mod.read_ref, Tuple{Ptr{Int}}, Base.RefValue{Int}),
             (mod.read_vec, Tuple{Ptr{Int},Int}, Vector{Int}),
             (mod.read_pairs, Tuple{Ptr{Int},Int}, typeof(mod.pairs)),
             (mod.print_ref, Tuple{}, Base.RefValue{Int}))
    VERSION >= v"1.11" && for (f, types, T) in cases
        # relocations are checked before being resolved, so keep them symbolic
        @test_throws_message(InvalidIRError,
                             PTX.code_execution(f, types; backend, patch=true)) do msg
            occursin("unsupported $(GPUCompiler.UNSUPPORTED_CONSTANT) (of type $T)", msg) &&
            occursin(r"\[\d+\] (read|print)_", msg)
        end
    end

    # Symbols and types are compared and passed along
    mod = @eval module $(gensym())
        compare_symbol(p::Ptr{Int}, s::Symbol) = (unsafe_store!(p, s === :b); return)
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
        function check_type(p::Ptr{Float64}, cond::Bool, value::Int32)
            x = produce(cond, value)
            x isa Float64 && unsafe_store!(p, x)
            return
        end
    end
    @test PTX.code_execution(mod.compare_symbol, Tuple{Ptr{Int},Symbol};
                             backend, patch=true) !== nothing
    @test PTX.code_execution(mod.check_type, Tuple{Ptr{Float64},Bool,Int32};
                             backend, patch=true) !== nothing
end

@testset "opaque constants" begin
    # a back-end can let code pass a constant along that it cannot read
    mod = @eval module $(gensym())
        const greeting = "hello"
        word(s::String) = reinterpret(UInt, ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), s))
        @noinline forward(p::Ptr{UInt}, s::String) = (unsafe_store!(p, word(s)); return)
        @noinline pick(flag::Bool) = flag ? "left" : "right"
        @noinline len(s::String) = ncodeunits(s)

        direct(p::Ptr{UInt}) = (unsafe_store!(p, word(greeting)); return)
        merged(p::Ptr{UInt}, flag::Bool) = (unsafe_store!(p, word(flag ? "yes" : "no")); return)
        passed(p::Ptr{UInt}, flag::Bool) = (forward(p, flag ? "yes" : "no"); return)
        returned(p::Ptr{UInt}, flag::Bool) = (forward(p, pick(flag)); return)

        read(p::Ptr{UInt8}, i::Int) = (unsafe_store!(p, codeunit(greeting, i)); return)
        read_in_callee(p::Ptr{Int}, flag::Bool) =
            (unsafe_store!(p, len(flag ? "yes" : "no!")); return)
        read_returned(p::Ptr{Int}, flag::Bool) =
            (unsafe_store!(p, ncodeunits(pick(flag))); return)
    end
    forwards = ((mod.direct, Tuple{Ptr{UInt}}), (mod.merged, Tuple{Ptr{UInt},Bool}),
                (mod.passed, Tuple{Ptr{UInt},Bool}), (mod.returned, Tuple{Ptr{UInt},Bool}))
    reads = ((mod.read, Tuple{Ptr{UInt8},Int}), (mod.read_in_callee, Tuple{Ptr{Int},Bool}),
             (mod.read_returned, Tuple{Ptr{Int},Bool}))
    # Julia 1.10 embeds the addresses itself, without relocation records to check
    if VERSION >= v"1.11"
        for (f, types) in forwards
            @test PTX.code_execution(f, types; backend, patch=true,
                                     opaque_strings=true) !== nothing
            # not without the back-end's say-so
            @test_throws_message(InvalidIRError,
                                 PTX.code_execution(f, types; backend, patch=true)) do msg
                occursin("unsupported $(GPUCompiler.UNSUPPORTED_CONSTANT) (of type String)", msg)
            end
        end
        for (f, types) in reads
            @test_throws_message(InvalidIRError,
                                 PTX.code_execution(f, types; backend, patch=true,
                                                    opaque_strings=true)) do msg
                occursin("unsupported $(GPUCompiler.UNSUPPORTED_CONSTANT) (of type String)", msg)
            end
        end
    end

    # the uses that count as passing the value along, including ones Julia does not emit
    job, _ = PTX.create_job(identity, (Nothing,); backend)
    function first_read(body)
        Context(; opaque_pointers=true) do ctx
            ir_mod = parse(LLVM.Module, """
                @slot = external global ptr
                @other_slot = external global ptr
                declare void @unknown(ptr)
                declare i64 @llvm.objectsize.i64.p0(ptr, i1, i1, i1)
                define internal void @variadic(i64 %n, ...) {
                  ret void
                }
                define internal ptr @id(ptr %x) {
                  ret ptr %x
                }
                define internal i8 @deref(ptr %x) {
                  %byte = load i8, ptr %x
                  ret i8 %byte
                }
                define void @kernel(i1 %flag, ptr %other, ptr %out) {
                  %value = load ptr, ptr @slot
                  $body
                  ret void
                }""")
            inst = GPUCompiler.constant_read(job, LLVM.globals(ir_mod)["slot"])
            inst === nothing ? nothing : string(inst)
        end
    end
    @test first_read("%sel = select i1 %flag, ptr %value, ptr %other") === nothing
    @test first_read("%cmp = icmp eq ptr %value, %other") === nothing
    @test first_read("%int = ptrtoint ptr %value to i64") === nothing
    @test first_read("store ptr %value, ptr %out") === nothing
    @test first_read("call void @unknown(ptr %value)") === nothing
    @test first_read("%same = call ptr @id(ptr %value)") === nothing
    @test occursin("load i8", first_read("%byte = load i8, ptr %value"))
    @test occursin("store i8", first_read("store i8 0, ptr %value"))
    @test occursin("getelementptr", first_read("%gep = getelementptr i8, ptr %value, i64 8"))
    @test occursin("load i8", first_read("%byte = call i8 @deref(ptr %value)"))
    @test occursin("load i8", first_read("""%same = call ptr @id(ptr %value)
                                            %byte = load i8, ptr %same"""))
    @test occursin("load i8", first_read("""%sel = select i1 %flag, ptr %value, ptr %other
                                            %byte = load i8, ptr %sel"""))
    # (the slot's address can be merged with others before the value is loaded)
    @test first_read("""%address = select i1 %flag, ptr @slot, ptr @other_slot
                        %merged = load ptr, ptr %address
                        store ptr %merged, ptr %out""") === nothing
    @test occursin("load i8", first_read("""%address = select i1 %flag, ptr @slot, ptr @other_slot
                                            %merged = load ptr, ptr %address
                                            %byte = load i8, ptr %merged"""))
    @test occursin("@variadic", first_read("call void (i64, ...) @variadic(i64 1, ptr %value)"))
    @test occursin("@llvm.objectsize", first_read(
        "%size = call i64 @llvm.objectsize.i64.p0(ptr %value, i1 0, i1 0, i1 0)"))
end

@testset "atomic validation" begin
    # atomics in Julia code are reported with the frame that performs them.
    # emit the atomic directly, as Julia's own intrinsics lower to a CAS loop calling `+`
    # (dynamically, on 1.10) or fold an unused swap into a store, depending on the version.
    mod = @eval module $(gensym())
        function kernel(p::Ptr{Int})
            Base.llvmcall("""%ptr = inttoptr i64 %0 to i64*
                             %old = atomicrmw add i64* %ptr, i64 1 monotonic, align 8
                             ret void""", Cvoid, Tuple{Ptr{Int}}, p)
            return
        end
    end
    @test_throws_message(InvalidIRError,
                         PTX.code_execution(mod.kernel, Tuple{Ptr{Int}};
                                            backend, cap=v"5.2")) do msg
        occursin("Reason: unsupported system-scope atomic operation (requires compute capability 6.0", msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end
    @test_throws_message(InvalidIRError,
                         PTX.code_execution(mod.kernel, Tuple{Ptr{Int}}; backend, cap=v"6.1",
                                            system_atomics=false)) do msg
        occursin("Reason: unsupported system-scope atomic operation (not supported on this platform", msg)
    end

    # in a function with several callers, they are listed too
    shared = @eval module $(gensym())
        @noinline function add(p::Ptr{Int})
            Base.llvmcall("""%ptr = inttoptr i64 %0 to i64*
                             %old = atomicrmw add i64* %ptr, i64 1 monotonic, align 8
                             ret void""", Cvoid, Tuple{Ptr{Int}}, p)
            return
        end
        function kernel(p::Ptr{Int})
            add(p)
            add(p + 8)
            return
        end
    end
    @test_throws_message(InvalidIRError,
                         PTX.code_execution(shared.kernel, Tuple{Ptr{Int}};
                                            backend, cap=v"5.2")) do msg
        occursin("Reason: unsupported system-scope atomic operation", msg) &&
        occursin("Called from several places:", msg) &&
        count("\n  kernel\n", msg) == 2
    end

    # (libNVVM doesn't support sm_61)
    if backend === :nvptx
        asm, _ = PTX.code_execution(mod.kernel, Tuple{Ptr{Int}}; backend, cap=v"6.1")
        @test occursin("atom.sys.global.add.u64", asm)
    end
end

@testset "float boxes" begin
    mod = @eval module $(gensym())
        function kernel(a,b)
            # Int32(a) may fail, throwing an `InexactError`, whose `@nospecialize`
            # constructor would box the Float32
            c = Int32(a)
            unsafe_store!(b, c)
            return
        end
    end

    # the exception object isn't constructed, as nothing looks at it
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_not "jl_box_float32"
        @check_not "gpu_gc_pool_alloc"
        PTX.code_llvm(mod.kernel, Tuple{Float32,Ptr{Float32}}; backend, dump_module=true)
    end
    PTX.code_native(devnull, mod.kernel, Tuple{Float32,Ptr{Float32}}; backend)
end

@testset "products fused as in the source" begin
    code(f, types; kwargs...) = sprint(io -> PTX.code_native(io, f, types; dump_module=true, kwargs...))
    # how many sums are fused, products rounded and sums rounded, and nothing is left to `ptxas`
    function rounded(f, types=NTuple{4,Float32}; kwargs...)
        ptx = code(f, types; backend, kwargs...)
        @test !occursin(r"\b(add|sub|mul)\.f\d", ptx)
        number(op) = length(collect(eachmatch(Regex("\\b$op\\.rn\\.f\\d"), ptx)))
        return (number("fma"), number("mul"), number("(add|sub)"))
    end

    @test rounded((a, b, c, d) -> a * b + c) == (1, 0, 0)
    @test rounded((a, b, c, d) -> c - a * b) == (1, 0, 0)
    @test rounded((a, b, c, d) -> -(a * b) - c) == (1, 0, 0)
    @test rounded((a, b, c, d) -> a * b * c + d) == (1, 1, 0)
    @test rounded((a, b, c) -> a * b + c, NTuple{3,Float64}) == (1, 0, 0)
    # what else uses the product doesn't matter
    @test rounded((a, b, c, d) -> (p = a * b; (p + c) * (p - d))) == (2, 1, 0)
    @test rounded((a, b, c, d) -> (p = a * b; (p + c) * p)) == (1, 2, 0)
    # two products, unless it is a `muladd`
    @test rounded((a, b, c, d) -> a * b + c * d) == (0, 2, 1)
    @test rounded((a, b, c, d) -> a * b - c * d) == (0, 2, 1)
    @test rounded((a, b, c, d) -> muladd(a, b, c * d)) == (1, 1, 0)
    @test rounded((a, b, c, d) -> muladd(a, b, -c * d)) == (1, 1, 0)
    # a product whose rounding error is computed stays rounded in all its sums, on every back-end
    twice(x, y, l, d) = (p = x * y; e = fma(x, y, -p) + l; h = p + e; (h, (p - h) + e))
    for backend in (:nvptx, :nvvm, :llvmgpu), f in (
            (x, y, l, d) -> foldl(*, twice(x, y, l, d)),
            (x, y, l, d) -> (e = fma(y, -x, x * y) - l; h = x * y - e; h * ((x * y - h) - e)))
        ptx = code(f, NTuple{4,Float32}; backend)
        @test length(collect(eachmatch(r"\bfma\.rn", ptx))) == 1
        @test length(collect(eachmatch(r"\b(add|sub)\.rn", ptx))) == 4
        @test !occursin(r"\b(add|sub|mul)\.f\d", ptx)
    end
    # also if a factor is a fused sum itself
    @test rounded((x, y, l, d) -> foldl(*, twice(x * l + d, y, l, d))) == (2, 2, 4)
    # not the error, but twice the product
    @test rounded((x, y, l, d) -> (p = x * y; fma(x, y, p) * (p + l))) == (2, 2, 0)
    function twice_precision(x, l, y, d)
        product = Base.TwicePrecision(x, l) * y
        return product.hi * product.lo
    end
    @test rounded(twice_precision)[1] == 1

    # operations that back-ends make themselves
    @test rounded((a, b, c, d) -> 2 * (a * b))[1] == 0
    @test rounded((a, b, c, d) -> round(a * b))[1] == 0
    # the rounds of a loop, although `1 * a` and `0 + c * d` are no operations
    @test rounded((a, b, c, d) -> (s = 1f0; for _ in 1:4; s = s * a + b; end; s)) == (3, 0, 1)
    @test rounded((a, b, c, d) -> (s = a * b; for i in 1:3; s += c * (d + i); end; s))[1] == 3

    # vectors
    vectors(x, y, z) = Base.llvmcall("""
        %p = fmul <2 x float> %0, %1
        %s = fadd <2 x float> %p, %2
        ret <2 x float> %s""", NTuple{2,VecElement{Float32}},
        Tuple{NTuple{2,VecElement{Float32}},NTuple{2,VecElement{Float32}},NTuple{2,VecElement{Float32}}}, x, y, z)
    pair = NTuple{2,VecElement{Float32}}
    @test rounded(vectors, Tuple{pair,pair,pair}) in ((2, 0, 0), (1, 0, 0))     # (one for both on newer chips)

    # LLVM would fuse this product with the flag `contract`, but only sees it after optimization
    hidden(a, b, c, d) = Base.llvmcall("""
        %p = fmul contract float %0, %1
        %i = bitcast float %p to i32
        %key = bitcast float %3 to i32
        %locked = xor i32 %i, %key
        %opened = xor i32 %locked, %key
        %q = bitcast i32 %opened to float
        %s = fadd contract float %q, %2
        ret float %s""", Float32, NTuple{4,Float32}, a, b, c, d)
    @test rounded(hidden) == (0, 1, 1)

    # explicit rounding stays
    @test rounded((a, b, c, d) -> ccall("llvm.nvvm.mul.rn.f", llvmcall, Float32, (Float32, Float32), a, b) + c) == (0, 1, 1)

    # as a part of the target, without it the back-end decides
    f = (a, b, c, d) -> (p = a * b; (p + c) * p)
    @test occursin("mul.f32", code(f, NTuple{4,Float32}; backend, fuse_products=false))
    jobs = map(on -> first(PTX.create_job(f, NTuple{4,Float32}; backend, fuse_products=on)), (true, false))
    @test hash(jobs[1].config.target) != hash(jobs[2].config.target)
    @test withenv(() -> PTXCompilerTarget(cap=v"7.0").fuse_products, "AEOLUS_INFRA_DISABLE" => "F56, F95") == false
end

@testset "FMA contraction" begin
    function contract(x)
        for _ in 1:8
            x = 2.001f0 * x - x
        end
        return x
    end

    ptx = sprint(io->PTX.code_native(io, contract, Tuple{Float32}; backend, fuse_products=false))
    @test occursin("mul.f32", ptx)
    @test occursin("sub.f32", ptx)
    @test !occursin("mul.rn.f32", ptx)
    @test !occursin("sub.rn.f32", ptx)
end

@testset "FMA contraction disabled" begin
    function contract(x)
        for _ in 1:8
            x = 2.001f0 * x - x
        end
        return x
    end

    ptx = sprint(io->PTX.code_native(io, contract, Tuple{Float32}; backend, fuse_products=false, fma_contraction=false))
    @test occursin("mul.rn.f32", ptx)
    @test occursin("sub.rn.f32", ptx)
    @test !occursin("fma", ptx)

    # explicitly contractable operations are still fused
    explicit(x) = muladd(2.001f0, x, -x)
    ptx = sprint(io->PTX.code_native(io, explicit, Tuple{Float32}; backend, fuse_products=false, fma_contraction=false))
    @test occursin("fma.rn.f32", ptx)

    job, _ = PTX.create_job(contract, Tuple{Float32}; backend, fuse_products=false, fma_contraction=false)
    fused, _ = PTX.create_job(contract, Tuple{Float32}; backend, fuse_products=false)
    @test hash(job.config.target) != hash(fused.config.target)
    @test GPUCompiler.cache_owner(job) != GPUCompiler.cache_owner(fused)
end

@testset "fastmath" begin
    # `fastmath=true` on the target calls `apply_fastmath!` from
    # `finish_linked_module!`, stamping `unsafe-fp-math` + fast-math flags on
    # every FP op and setting `denormal-fp-math-f32` so NVPTX picks the FTZ
    # variants. Sweep both axes (IR attributes + PTX selection) across the
    # flag.
    for fastmath in (false, true)
        # IR attributes; the back-end selects approximate instructions from these.
        @test @filecheck PTX.code_llvm(Tuple{Ptr{Float32},Ptr{Float32}};
                                       backend, dump_module=true, fastmath) do x, out
            @check_not cond=!fastmath "unsafe-fp-math"
            @check_not cond=!fastmath "denormal-fp-math-f32"
            @check     cond=!fastmath "call float @llvm.sqrt.f32"
            @check     cond=fastmath  "call fast float @llvm.sqrt.f32"
            @check     cond=fastmath  "\"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\""
            @check     cond=fastmath  "\"unsafe-fp-math\"=\"true\""
            unsafe_store!(out, sqrt(unsafe_load(x)))
            return
        end
        # PTX-level selection.
        @test @filecheck PTX.code_native(Tuple{Ptr{Float32},Ptr{Float32}}; backend, fastmath) do x, out
            @check     cond=fastmath  "sqrt.approx.ftz.f32"
            @check     cond=!fastmath "sqrt.rn.f32"
            @check_not cond=!fastmath "sqrt.approx"
            unsafe_store!(out, sqrt(unsafe_load(x)))
            return
        end
    end
end

@testset "fastmath fdiv/fsqrt" begin
    # `afn`-flagged f32 fdiv / `llvm.sqrt.f32` are selected as
    # `*.approx{,.ftz}.f32` by the back-end. For f64, `PTXFDivFastPass` and
    # `PTXFSqrtFastPass` rewrite fdiv → `rcp.approx.ftz.d` + Newton refinement
    # and sqrt → `rcp.approx.ftz.d(rsqrt.approx.d(x))` (NVPTX has no native
    # fast f64). Per-call `@fastmath` is what we test here; the job-wide path
    # is covered by the testset above.

    @test @filecheck PTX.code_native(Tuple{Float32, Float32}; backend) do x, y
        @check "div.approx.f32"
        @fastmath x / y
    end
    @test @filecheck PTX.code_native(Tuple{Float32, Float32}; backend) do x, y
        @check_not "div.approx"
        x / y
    end
    @test @filecheck PTX.code_native(Tuple{Float64, Float64}; backend) do x, y
        @check "rcp.approx.ftz.f64"
        @fastmath x / y
    end
    @test @filecheck PTX.code_native(Tuple{Float64, Float64}; backend) do x, y
        @check_not "rcp.approx"
        x / y
    end

    @test @filecheck PTX.code_native(Tuple{Float32}; backend) do x
        @check "sqrt.approx.f32"
        @fastmath sqrt(x)
    end
    @test @filecheck PTX.code_native(Tuple{Float32}; backend) do x
        @check "sqrt.rn.f32"
        @check_not "sqrt.approx"
        sqrt(x)
    end
    @test @filecheck PTX.code_native(Tuple{Float64}; backend) do x
        @check "rsqrt.approx.f64"
        @check "rcp.approx.ftz.f64"
        @fastmath sqrt(x)
    end
    @test @filecheck PTX.code_native(Tuple{Float64}; backend) do x
        @check "sqrt.rn.f64"
        @check_not "rsqrt"
        sqrt(x)
    end
end

@testset "fastmath rsqrt" begin
    # `fdiv afn 1.0, sqrt afn(x)` folds to a single `rsqrt.approx`
    # instruction: for f32 by the back-end's ISel patterns, for f64 by
    # `PTXRSqrtFastPass` (which must claim the pattern before the per-op f64
    # rewrites expand it into `rcp(rsqrt(...))` and a Newton step). Without
    # afn on both operands, the fold doesn't fire — it would change precision.
    mod = @eval module $(gensym())
        rsqrt32_fast(x::Float32) = @fastmath 1f0 / sqrt(x)
        rsqrt64_fast(x::Float64) = @fastmath 1.0 / sqrt(x)
        rsqrt32(x::Float32) = 1f0 / sqrt(x)
        rsqrt64(x::Float64) = 1.0 / sqrt(x)
    end

    @test @filecheck begin
        @check "rsqrt.approx.f32"
        @check_not "sqrt.approx"
        @check_not "div.approx"
        PTX.code_native(mod.rsqrt32_fast, Tuple{Float32}; backend)
    end
    @test @filecheck begin
        @check "rsqrt.approx.ftz.f32"
        @check_not "sqrt.approx"
        @check_not "div.approx"
        PTX.code_native(mod.rsqrt32_fast, Tuple{Float32}; backend, fastmath=true)
    end
    @test @filecheck begin
        @check "rsqrt.approx.f64"
        @check_not "rcp.approx"
        PTX.code_native(mod.rsqrt64_fast, Tuple{Float64}; backend)
    end
    @test @filecheck begin
        # job-wide fastmath stamps afn on all FP ops, so the pattern still fires
        @check "rsqrt.approx.f64"
        @check_not "rcp.approx"
        PTX.code_native(mod.rsqrt64, Tuple{Float64}; backend, fastmath=true)
    end

    # Without afn, plain `1/sqrt(x)` must NOT fold to rsqrt: it would change
    # precision. The non-fast f64 emits `sqrt.rn.f64 + div.rn.f64`.
    @test @filecheck begin
        @check "sqrt.rn.f64"
        @check_not "rsqrt.approx"
        PTX.code_native(mod.rsqrt64, Tuple{Float64}; backend)
    end
end

@testset "fastmath f32 approximations" begin
    # each operation selects exactly one approximate instruction (`1f0 / sqrt(x)` is a
    # single `rsqrt`, `1f0 / x` a single `rcp`), with the FTZ variant under job-wide fastmath
    mod = @eval module $(gensym())
        sqrt_fast(ptr, x) = (unsafe_store!(ptr, @fastmath sqrt(x)); nothing)
        div_fast(ptr, x, y) = (unsafe_store!(ptr, @fastmath x / y); nothing)
        inv_fast(ptr, x) = (unsafe_store!(ptr, @fastmath 1f0 / x); nothing)
        rsqrt_fast(ptr, x) = (unsafe_store!(ptr, @fastmath 1f0 / sqrt(x)); nothing)
    end
    for (f, types, instr) in ((mod.sqrt_fast, Tuple{Ptr{Float32},Float32}, "sqrt"),
                              (mod.div_fast, Tuple{Ptr{Float32},Float32,Float32}, "div"),
                              (mod.inv_fast, Tuple{Ptr{Float32},Float32}, "rcp"),
                              (mod.rsqrt_fast, Tuple{Ptr{Float32},Float32}, "rsqrt"))
        @test @filecheck begin
            @check "$instr.approx.f32"
            @check_not "{{(rcp|sqrt|div).approx}}"
            PTX.code_native(f, types; backend)
        end
        @test @filecheck begin
            @check "$instr.approx.ftz.f32"
            @check_not "{{(rcp|sqrt|div).approx}}"
            PTX.code_native(f, types; backend, fastmath=true)
        end
    end
end

@testset "fastmath on vectors" begin
    mod = @eval module $(gensym())
        const V = NTuple{2,VecElement{Float32}}
        div_fast(ptr, x, y) = unsafe_store!(ptr, Base.llvmcall("""
            %r = fdiv afn <2 x float> %0, %1
            ret <2 x float> %r""", V, Tuple{V,V}, x, y))
        # a full module, as Julia 1.10 does not declare intrinsics used by `llvmcall`
        rsqrt_fast(ptr, x) = unsafe_store!(ptr, Base.llvmcall(("""
            define <2 x float> @entry(<2 x float> %0) #0 {
              %s = call afn <2 x float> @llvm.sqrt.v2f32(<2 x float> %0)
              %r = fdiv afn <2 x float> <float 1.0, float 1.0>, %s
              ret <2 x float> %r
            }
            declare <2 x float> @llvm.sqrt.v2f32(<2 x float>)
            attributes #0 = { alwaysinline }""", "entry"), V, Tuple{V}, x))
    end
    @test @filecheck begin
        @check "div.approx.f32"
        @check "div.approx.f32"
        PTX.code_native(mod.div_fast, Tuple{Ptr{mod.V},mod.V,mod.V}; backend)
    end
    @test @filecheck begin
        @check "rsqrt.approx.f32"
        @check "rsqrt.approx.f32"
        @check_not "{{(rcp|[^r]sqrt|div).approx}}"
        PTX.code_native(mod.rsqrt_fast, Tuple{Ptr{mod.V},mod.V}; backend)
    end
end

@testset "atomic scopes and orderings" begin
    # (typed-pointer IR, which also parses with opaque pointers)
    mod = @eval module $(gensym())
        system(p) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i64*
            %o = atomicrmw add i64* %p, i64 1 monotonic, align 8
            ret void""", Cvoid, Tuple{Ptr{Int}}, p)
        device_seq_cst(p) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i64*
            %o = atomicrmw add i64* %p, i64 1 syncscope("device") seq_cst, align 8
            ret void""", Cvoid, Tuple{Ptr{Int}}, p)
    end
    @test @filecheck begin
        @check "atom.relaxed.sys.global.add.u64"
        PTX.code_native(mod.system, Tuple{Ptr{Int}}; backend, kernel=true)
    end
    @test @filecheck begin
        @check "fence.sc.gpu"
        @check "atom.acquire.gpu.global.add.u64"
        PTX.code_native(mod.device_seq_cst, Tuple{Ptr{Int}}; backend, kernel=true)
    end
end

@testset "debug info" begin
    mod = @eval module $(gensym())
        kernel(ptr, x) = (unsafe_store!(ptr, x * x + 1f0); nothing)
    end
    # line tables at debug level 1, full debug info at level 2.
    # (for an architecture that ptxas from CUDA 13 still supports)
    for (debug_level, ptxas_flag) in ((1, "--generate-line-info"), (2, "--device-debug"))
        asm, _ = PTX.code_execution(mod.kernel, Tuple{Ptr{Float32},Float32};
                                    backend, cap=v"7.5", ptx=v"6.3", target_debuginfo=true,
                                    debug_level)
        @test @filecheck begin
            @check ".target sm_75, debug"
            @check ".loc"
            @check ".file {{[0-9]+}} \"{{.*}}pointer.jl\""
            @check ".section .debug_info"
            asm
        end

        # ptxas accepts it with the flags CUDA.jl passes at that level
        CUDA_Compiler_jll.is_available() || continue
        path = tempname() * ".ptx"
        write(path, asm)
        try
            @test success(`$(CUDA_Compiler_jll.ptxas()) -arch=sm_75 $ptxas_flag $path -o $path.cubin`)
        finally
            rm(path; force=true)
            rm("$path.cubin"; force=true)
        end
    end
end

@testset "loops with bounds checks" begin
    # NVPTX's code generator strength-reduces loops that exit through bounds checks, and
    # libNVVM's doesn't (see `optimize_nvvm!`)
    mod = @eval module $(gensym())
        # strided accesses: the address is a multiplication of the induction variable
        function strided(out::Ptr{Float32}, a::Ptr{Float32}, stride::Int, n::Int, len::Int)
            acc = 0f0
            for i in 1:n
                idx = (i - 1) * stride + 1
                idx <= len || throw(BoundsError())
                acc += unsafe_load(a, idx)
            end
            unsafe_store!(out, acc)
            return
        end
    end

    # inside the loop, the address is incremented by the stride instead of recomputed.
    # (once unrolled, the remainder iteration may still multiply, outside of the loop.)
    @test @filecheck begin
        @check_label ".entry"
        @check "[[LOOP:\\\$L__BB[0-9_]+]]:"
        @check_not "{{(mul|mad)\\.(lo|wide)}}"
        @check "bra{{(\\.uni)?}}{{[ \t]+}}[[LOOP]];"
        PTX.code_native(mod.strided, Tuple{Ptr{Float32},Ptr{Float32},Int,Int,Int};
                        backend, kernel=true)
    end
end

@testset "feature_set" begin
    # PTXCompilerTarget.feature_set controls the suffix on the LLVM CPU name, which is
    # what the NVPTX backend uses to flip `hasArchAccelFeatures()`. Verify it makes its
    # way into the `.target` directive that LLVM emits and into the hash.

    mod = @eval module $(gensym())
        kernel() = return
    end

    # cpu_name reflects feature_set
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0")) == "sm_90"
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0", feature_set=:baseline)) == "sm_90"
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0", feature_set=:arch)) == "sm_90a"
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"10.0", feature_set=:family)) == "sm_100f"
    @test_throws ErrorException GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0", feature_set=:bogus))

    # hash must discriminate, otherwise two targets differing only on feature_set
    # could compare equal inside cache-owner keys.
    @test hash(PTXCompilerTarget(cap=v"9.0", feature_set=:baseline)) !=
          hash(PTXCompilerTarget(cap=v"9.0", feature_set=:arch))

    # LLVM picked up `sm_90a` in v18 (NVPTX.td); older releases don't know the suffix.
    if LLVM.version() >= v"18"
        @test @filecheck begin
            @check ".target sm_90a"
            PTX.code_native(mod.kernel, Tuple{}; backend, cap=v"9.0", ptx=v"8.0",
                            feature_set=:arch, kernel=true, dump_module=true)
        end
    end
    # `sm_100f` (and the rest of the family-/arch-specific Blackwell variants) was added in LLVM 20.
    if LLVM.version() >= v"20"
        @test @filecheck begin
            @check ".target sm_100f"
            PTX.code_native(mod.kernel, Tuple{}; backend, cap=v"10.0", ptx=v"8.8",
                            feature_set=:family, kernel=true, dump_module=true)
        end
        @test @filecheck begin
            @check ".target sm_100a"
            PTX.code_native(mod.kernel, Tuple{}; backend, cap=v"10.0", ptx=v"8.6",
                            feature_set=:arch, kernel=true, dump_module=true)
        end
    end
end

@testset "div.full (no-ftz), Markstein shared_recip, per-module lsr, and streaming mem" begin
    @test hash(PTXCompilerTarget(cap=v"9.0", ftz=false)) !=
          hash(PTXCompilerTarget(cap=v"9.0", ftz=true))
    @test hash(PTXCompilerTarget(cap=v"9.0", prec_div=2)) !=
          hash(PTXCompilerTarget(cap=v"9.0", prec_div=1))
    @test hash(PTXCompilerTarget(cap=v"9.0", lsr=true)) !=
          hash(PTXCompilerTarget(cap=v"9.0", lsr=false))
    @test hash(PTXCompilerTarget(cap=v"9.0", shared_recip=:none)) !=
          hash(PTXCompilerTarget(cap=v"9.0", shared_recip=:rcp_2nr_markstein))

    mod = @eval module $(gensym())
        using Core.Intrinsics: llvmcall
        using LLVM.Interop: unsafe_load, unsafe_store!
        struct Buf
            ptr::Core.LLVMPtr{Float32,1}
        end
        @inline tidx() = ccall("llvm.nvvm.read.ptx.sreg.tid.x", llvmcall, Int32, ())
        function safe_divide_kernel(out::Ptr{Float32}, a::Float32, b::Float32)
            r = ifelse(b == 0.0f0, 0.0f0, a / b)
            unsafe_store!(out, r)
            return
        end
        function shared_div_kernel(o1::Ptr{Float32}, o2::Ptr{Float32}, o3::Ptr{Float32},
                                   a1::Float32, a2::Float32, a3::Float32, d::Float32)
            unsafe_store!(o1, a1 / d)
            unsafe_store!(o2, a2 / d)
            unsafe_store!(o3, a3 / d)
            return
        end
        function stream_kernel(out::Buf, inp::Buf)
            i = Int(tidx()) + 1
            v = unsafe_load(inp.ptr, i, Val(4))
            unsafe_store!(out.ptr, v * 2.0f0 + 1.0f0, i, Val(4))
            return
        end
    end

    # 1. div.full.f32 NEVER emits .ftz even when ftz=true (prevents 0/0 = NaN on subnormals)
    if backend === :nvptx
        ptx_df = sprint(io -> PTX.code_native(io, mod.safe_divide_kernel,
                                              Tuple{Ptr{Float32},Float32,Float32};
                                              backend, cap=v"9.0", ptx=v"8.0",
                                              ftz=true, prec_div=1, kernel=true))
        @test occursin("div.full.f32", ptx_df)
        @test !occursin("div.full.ftz.f32", ptx_df)
    end

    # 2. VarBp_rcp2nr_markstein emits 1 shared rcp.approx.f32 (NO .ftz) + Markstein FMAs
    ptx_mk = sprint(io -> PTX.code_native(io, mod.shared_div_kernel,
                                          Tuple{Ptr{Float32},Ptr{Float32},Ptr{Float32},Float32,Float32,Float32,Float32};
                                          backend, cap=v"9.0", ptx=v"8.0",
                                          shared_recip=:rcp_2nr_markstein, kernel=true))
    @test length(collect(eachmatch(r"rcp\.approx\.f32", ptx_mk))) == 1
    @test !occursin("rcp.approx.ftz.f32", ptx_mk)
    @test !occursin("div.rn.f32", ptx_mk)

    # 3. Streaming stores (`st.global.L1::no_allocate.L2::cache_hint`) & L2::256B loads
    if backend === :nvptx
        ptx_st = sprint(io -> PTX.code_native(io, mod.stream_kernel,
                                              Tuple{mod.Buf, mod.Buf};
                                              backend, cap=v"9.0", ptx=v"8.0", kernel=true,
                                              alias_classes=[(2, 0, 1), (3, 0, 2)],
                                              invariant_loads=true,
                                              streaming_stores=[1],
                                              l2_256b_loads=[2]))
        @test occursin("createpolicy.fractional.L2::evict_first.b64", ptx_st)
        @test occursin("st.global.L1::no_allocate.L2::cache_hint", ptx_st)
        @test occursin("ld.global.nc.L2::256B", ptx_st)

        # 4. 32B alignment guard & WAW safety on sm_100 paired v8 streaming stores
        LLVM.Context() do ctx
            function _mk_pair_mod(align1::Int, with_waw::Bool)
                waw_line = with_waw ? "  store float 0.0, float addrspace(1)* %q, align 4, !alias.scope !2\n" : ""
                ir = """
                define ptx_kernel void @k_pair(<4 x float> addrspace(1)* %p, float addrspace(1)* %q, <4 x float> %v1, <4 x float> %v2) {
                entry:
                  %p0 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %p, i64 0
                  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %p, i64 1
                  store <4 x float> %v1, <4 x float> addrspace(1)* %p0, align $align1, !alias.scope !2
                $(waw_line)  store <4 x float> %v2, <4 x float> addrspace(1)* %p1, align 16, !alias.scope !2
                  ret void
                }
                !0 = distinct !{!0, !"dom"}
                !1 = distinct !{!1, !0, !"wo_scope"}
                !2 = !{!1}
                !gpu.writeonly_streaming_scopes = !{!3}
                !3 = !{!"k_pair", i32 1, !"wo_scope"}
                """
                parse(LLVM.Module, ir)
            end
            function _mk_load_mod(align1::Int)
                ir = """
                declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
                define ptx_kernel void @k_ld(<4 x float> addrspace(1)* %p, float addrspace(1)* %out) {
                entry:
                  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
                  %tid64 = zext i32 %tid to i64
                  %base = shl i64 %tid64, 1
                  %p0 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %p, i64 %base
                  %i1 = add i64 %base, 1
                  %p1 = getelementptr inbounds <4 x float>, <4 x float> addrspace(1)* %p, i64 %i1
                  %v0 = load <4 x float>, <4 x float> addrspace(1)* %p0, align $align1, !alias.scope !2, !invariant.load !4
                  %v1 = load <4 x float>, <4 x float> addrspace(1)* %p1, align 16, !alias.scope !2, !invariant.load !4
                  %e0 = extractelement <4 x float> %v0, i32 0
                  %e1 = extractelement <4 x float> %v1, i32 0
                  %s = fadd float %e0, %e1
                  store float %s, float addrspace(1)* %out, align 4
                  ret void
                }
                !0 = distinct !{!0, !"dom"}
                !1 = distinct !{!1, !0, !"ro_scope"}
                !2 = !{!1}
                !gpu.readonly_l2_256b_scopes = !{!3}
                !3 = !{!"k_ld", !"ro_scope"}
                !4 = !{}
                """
                parse(LLVM.Module, ir)
            end
            src_dummy = GPUCompiler.methodinstance(typeof(mod.stream_kernel), Tuple{mod.Buf, mod.Buf}, Base.get_world_counter())
            tgt100 = PTXCompilerTarget(; cap=v"10.0", ptx=v"8.8", backend=:nvptx)
            job100 = CompilerJob(src_dummy, CompilerConfig(tgt100, PTX.CompilerParams(); kernel=true))

            # align 16: MUST NOT pair into 32B v8/v4.b64 store (sm_100 trap guard)
            m16 = _mk_pair_mod(16, false)
            GPUCompiler.lower_ptx_streaming_mem!(job100, m16, m16.functions["k_pair"])
            ir16 = string(m16)
            @test !occursin(".v8.f32", ir16) && !occursin(".v4.b64", ir16)
            @test occursin("st.global.L1::no_allocate.L2::cache_hint", ir16)
            LLVM.verify(m16); dispose(m16)

            # align 4 (< 16 for <4 x float>): MUST NOT lower to vector inline asm
            m4 = _mk_pair_mod(4, false)
            GPUCompiler.lower_ptx_streaming_mem!(job100, m4, m4.functions["k_pair"])
            ir4 = string(m4)
            @test occursin("store <4 x float> %v1", ir4)
            LLVM.verify(m4); dispose(m4)

            # align 32, clean: pairs into 32B store
            m32 = _mk_pair_mod(32, false)
            GPUCompiler.lower_ptx_streaming_mem!(job100, m32, m32.functions["k_pair"])
            ir32 = string(m32)
            @test occursin(".v8.f32", ir32) || occursin(".v4.b64", ir32)
            LLVM.verify(m32); dispose(m32)

            # align 32 with intervening same-scope store: MUST NOT reorder/pair (WAW guard)
            mwaw = _mk_pair_mod(32, true)
            GPUCompiler.lower_ptx_streaming_mem!(job100, mwaw, mwaw.functions["k_pair"])
            irwaw = string(mwaw)
            @test !occursin(".v8.f32", irwaw) && !occursin(".v4.b64", irwaw)
            LLVM.verify(mwaw); dispose(mwaw)

            # Paired L2::256B loads: align 16 must not pair, align 4 stays LLVM load, align 32 pairs
            ml16 = _mk_load_mod(16)
            GPUCompiler.lower_ptx_streaming_mem!(job100, ml16, ml16.functions["k_ld"])
            irl16 = string(ml16)
            @test !occursin(".v8.f32", irl16) && !occursin(".v4.b64", irl16)
            @test occursin("ld.global.nc.L2::256B", irl16)
            LLVM.verify(ml16); dispose(ml16)

            ml4 = _mk_load_mod(4)
            GPUCompiler.lower_ptx_streaming_mem!(job100, ml4, ml4.functions["k_ld"])
            @test occursin("load <4 x float>", string(ml4))
            LLVM.verify(ml4); dispose(ml4)

            ml32 = _mk_load_mod(32)
            GPUCompiler.lower_ptx_streaming_mem!(job100, ml32, ml32.functions["k_ld"])
            irl32 = string(ml32)
            @test occursin(".v8.f32", irl32) || occursin(".v4.b64", irl32)
            LLVM.verify(ml32); dispose(ml32)
        end

        # 5. libLLVMGPU rounds explicitly, or :nvptx does if the library was loaded for other jobs
        mod_fma = @eval module $(gensym())
            kernel(out::Ptr{Float32}, a::Float32, b::Float32, c::Float32) =
                (unsafe_store!(out, a * b + c); return)
        end
        ptx_nofma = sprint(io -> PTX.code_native(io, mod_fma.kernel,
                                                 Tuple{Ptr{Float32},Float32,Float32,Float32};
                                                 backend=:llvmgpu, cap=v"9.0", ptx=v"8.0",
                                                 fuse_products=false, fma_contraction=false, kernel=true))
        @test occursin("mul.rn.f32", ptx_nofma)
        @test occursin("add.rn.f32", ptx_nofma)
        @test !occursin("fma.rn.f32", ptx_nofma)
    end
end

@testset "P3 passes, DualScalarSLP, SparseWarpDispatch, and custom IR-pass hooks" begin
    @test hash(PTXCompilerTarget(cap=v"10.0", math_diet=:none)) !=
          hash(PTXCompilerTarget(cap=v"10.0", math_diet=:sfu_diet_keep_pow))
    @test hash(PTXCompilerTarget(cap=v"10.0", cold_outline=:none)) !=
          hash(PTXCompilerTarget(cap=v"10.0", cold_outline=:body))
    @test hash(PTXCompilerTarget(cap=v"10.0", dual_scalar_slp=false)) !=
          hash(PTXCompilerTarget(cap=v"10.0", dual_scalar_slp=true))
    @test hash(PTXCompilerTarget(cap=v"10.0", sparse_warp=:none)) !=
          hash(PTXCompilerTarget(cap=v"10.0", sparse_warp=:bitmask_1bit))

    # 1. emit_1mufu_cbrt! with ftz=false emits 2^24 subnormal prescaling guard
    LLVM.Context() do ctx
        ir = """
        declare float @__nv_cbrtf(float)
        define float @test_cbrt(float %x) {
        entry:
            %r = call float @__nv_cbrtf(float %x)
            ret float %r
        }
        """
        m_noftz = parse(LLVM.Module, ir)
        res = GPUCompiler.apply_transcendental_diet_pre_opt!(m_noftz, :sfu_diet_keep_pow; ftz=false)
        @test res.n_trans == 1
        ir_str = string(m_noftz)
        @test occursin("fcmp olt float", ir_str)
        @test occursin("1.6777216", ir_str) || occursin("0x4170000000000000", ir_str) || occursin("16777216", ir_str) || occursin("0x3810000000000000", ir_str)
        @test occursin("llvm.nvvm.rcp.approx.ftz.f", ir_str)
        LLVM.verify(m_noftz)
        dispose(m_noftz)
    end

    # 2. weno_mantissa_batch_rcp! respects only_positive_weno=true and preserves sign bit
    LLVM.Context() do ctx
        ir_neg = """
        declare float @llvm.nvvm.rcp.approx.ftz.f(float)
        define float @test_neg(float %a, float %b, float %c) {
        entry:
            %r1 = call float @llvm.nvvm.rcp.approx.ftz.f(float %a)
            %r2 = call float @llvm.nvvm.rcp.approx.ftz.f(float %b)
            %r3 = call float @llvm.nvvm.rcp.approx.ftz.f(float %c)
            %s1 = fadd float %r1, %r2
            %s2 = fadd float %s1, %r3
            ret float %s2
        }
        """
        m1 = parse(LLVM.Module, ir_neg)
        r_safe = GPUCompiler.DualScalarSLP.weno_mantissa_batch_rcp!(m1; batch_size=3, only_positive_weno=true)
        @test r_safe.batches == 0
        @test r_safe.after == 3
        LLVM.verify(m1)
        dispose(m1)

        m2 = parse(LLVM.Module, ir_neg)
        r_uns = GPUCompiler.DualScalarSLP.weno_mantissa_batch_rcp!(m2; batch_size=3, only_positive_weno=false)
        @test r_uns.batches == 1
        @test r_uns.after == 1
        @test occursin("-2147483648", string(m2)) # sign mask 0x80000000 preserved!
        LLVM.verify(m2)
        dispose(m2)

        ir_pos = """
        declare float @llvm.nvvm.rcp.approx.ftz.f(float)
        declare float @llvm.maximum.f32(float, float)
        define float @test_weno(float %x, float %y, float %z, float %tau) {
        entry:
            %b0 = fmul float %x, %x
            %b1 = fmul float %y, %y
            %b2 = fmul float %z, %z
            %eps = call float @llvm.maximum.f32(float %tau, float 0x3810000000000000)
            %d0 = fadd float %b0, %eps
            %d1 = fadd float %b1, %eps
            %d2 = fadd float %b2, %eps
            %r0 = call float @llvm.nvvm.rcp.approx.ftz.f(float %d0)
            %r1 = call float @llvm.nvvm.rcp.approx.ftz.f(float %d1)
            %r2 = call float @llvm.nvvm.rcp.approx.ftz.f(float %d2)
            %s1 = fadd float %r0, %r1
            %s2 = fadd float %s1, %r2
            ret float %s2
        }
        """
        m3 = parse(LLVM.Module, ir_pos)
        r_pos = GPUCompiler.DualScalarSLP.weno_mantissa_batch_rcp!(m3; batch_size=3, only_positive_weno=true)
        @test r_pos.batches == 1
        @test r_pos.after == 1
        LLVM.verify(m3)
        dispose(m3)
    end

    # 3. DualScalarSLP packs twin scalar fma chains into <2 x float>
    mod_slp = @eval module $(gensym())
        function paired_kernel(o1::Ptr{Float32}, o2::Ptr{Float32},
                               a1::Float32, b1::Float32, c1::Float32,
                               a2::Float32, b2::Float32, c2::Float32)
            x1 = fma(a1, b1, c1)
            x2 = fma(a2, b2, c2)
            y1 = fma(x1, b1, a1)
            y2 = fma(x2, b2, a2)
            unsafe_store!(o1, y1)
            unsafe_store!(o2, y2)
            return
        end
    end
    tt_slp = Tuple{Ptr{Float32},Ptr{Float32},Float32,Float32,Float32,Float32,Float32,Float32}
    ir_slp = sprint(io -> PTX.code_llvm(io, mod_slp.paired_kernel, tt_slp; backend,
                                        cap=v"10.0", ptx=v"8.8", kernel=true, raw=true,
                                        dual_scalar_slp=true))
    @test occursin("<2 x float>", ir_slp)

    # 4. SparseWarpDispatch appends __sparse_warp_mask + warp-uniform early-exit prologue
    ir_sp = sprint(io -> PTX.code_llvm(io, mod_slp.paired_kernel, tt_slp; backend,
                                       cap=v"9.0", ptx=v"8.0", kernel=true, raw=true,
                                       sparse_warp=:bitmask_1bit))
    @test occursin("__sparse_warp_mask", ir_sp)
    @test occursin("sparse_warp_entry", ir_sp)
    @test occursin("ld.global.nc.u32", ir_sp)

    # 5. Custom IR-pass plugin hooks (ptx_pre_opt_passes & ptx_finish_ir_passes)
    pre_hits = Ref(0)
    post_hits = Ref(0)
    mod_hook = @eval module $(gensym())
        using ..GPUCompiler
        import ..PTX
        struct HookParams <: AbstractCompilerParams
            pre_hits::Base.RefValue{Int}
            post_hits::Base.RefValue{Int}
        end
        GPUCompiler.runtime_module(::CompilerJob{PTXCompilerTarget,HookParams}) = PTX.PTXTestRuntime
        function GPUCompiler.ptx_pre_opt_passes(job::CompilerJob{PTXCompilerTarget,HookParams})
            hits = job.config.params.pre_hits
            return ((j, m) -> (hits[] += 1; nothing),)
        end
        function GPUCompiler.ptx_finish_ir_passes(job::CompilerJob{PTXCompilerTarget,HookParams})
            hits = job.config.params.post_hits
            return ((j, m, e) -> (hits[] += 1; nothing),)
        end
        kernel(p::Ptr{Float32}, x::Float32) = (unsafe_store!(p, x + 1f0); return)
    end
    src_h = GPUCompiler.methodinstance(typeof(mod_hook.kernel), Tuple{Ptr{Float32},Float32}, Base.get_world_counter())
    cfg_h = GPUCompiler.CompilerConfig(PTXCompilerTarget(; cap=v"9.0", ptx=v"8.0", backend),
                                       mod_hook.HookParams(pre_hits, post_hits); kernel=true)
    job_h = GPUCompiler.CompilerJob(src_h, cfg_h)
    GPUCompiler.code_llvm(devnull, job_h)
    @test pre_hits[] == 1
    @test post_hits[] == 1

    # 6. Soundness regressions for transcendental diet, outliner, DualScalarSLP, and SparseWarpDispatch
    LLVM.Context() do ctx
        # 6a. apply_transcendental_diet_post_opt!(ftz=false) uses NO-.ftz rcp/sqrt/rsqrt intrinsics
        ir_diet = """
        declare float @llvm.sqrt.f32(float)
        define float @test_diet(float %a, float %b, float %d) {
        entry:
          %q1 = fdiv float %a, %d
          %q2 = fdiv float %b, %d
          %sq = call float @llvm.sqrt.f32(float %a)
          %sq2 = call float @llvm.sqrt.f32(float %b)
          %rsq = fdiv float 1.0, %sq2
          %s1 = fadd float %q1, %q2
          %s2 = fadd float %s1, %sq
          %s3 = fadd float %s2, %rsq
          ret float %s3
        }
        """
        md_noftz = parse(LLVM.Module, ir_diet)
        GPUCompiler.apply_transcendental_diet_post_opt!(md_noftz, :recip_cse_2ulp; ftz=false)
        s_noftz = string(md_noftz)
        @test occursin("llvm.nvvm.div.full(", s_noftz)
        @test occursin("llvm.nvvm.sqrt.approx.f(", s_noftz)
        @test occursin("llvm.nvvm.rsqrt.approx.f(", s_noftz)
        @test !occursin(".ftz.f", s_noftz)
        LLVM.verify(md_noftz); dispose(md_noftz)

        # 6b. dual_scalar_pack! & seed_dual_scalar_slp! reject RAW load / barrier between twin stores
        ir_raw = """
        define ptx_kernel void @k_raw(float* %p1, float* %p2, float %a, float %b) {
        entry:
          %x1 = fadd float %a, %b
          store float %x1, float* %p1, align 4
          %v = load float, float* %p1, align 4
          %x2 = fadd float %v, %b
          store float %x2, float* %p2, align 4
          ret void
        }
        """
        m_raw1 = parse(LLVM.Module, ir_raw)
        @test GPUCompiler.DualScalarSLP.seed_dual_scalar_slp!(m_raw1) == 0
        LLVM.verify(m_raw1); dispose(m_raw1)

        m_raw2 = parse(LLVM.Module, ir_raw)
        st_raw = GPUCompiler.DualScalarSLP.dual_scalar_pack!(m_raw2)
        @test st_raw[:pairs_packed] == 0
        LLVM.verify(m_raw2); dispose(m_raw2)

        # 6c. merge_twin_predicate_diamonds! rejects d1.side store (RAW) & conditional side load hoisting
        ir_diam = """
        define void @k_diam(i1 %c, float* %p, float* %q) {
        entry:
          br i1 %c, label %s1, label %m1
        s1:
          store float 1.0, float* %p, align 4
          br label %m1
        m1:
          %lv = load float, float* %p, align 4
          br i1 %c, label %s2, label %m2
        s2:
          %v2 = fadd float %lv, 2.0
          br label %m2
        m2:
          %res = phi float [ %v2, %s2 ], [ 0.0, %m1 ]
          store float %res, float* %q, align 4
          ret void
        }
        """
        m_diam = parse(LLVM.Module, ir_diam)
        @test GPUCompiler.DualScalarSLP.merge_twin_predicate_diamonds!(m_diam.functions["k_diam"]) == 0
        LLVM.verify(m_diam); dispose(m_diam)

        ir_spec = """
        define float @k_spec(i1 %c, i1 %guard, float* %p) {
        entry:
          br i1 %c, label %s1, label %m1
        s1:
          %t1 = fadd float 1.0, 2.0
          br label %m1
        m1:
          %p1 = phi float [ %t1, %s1 ], [ 0.0, %entry ]
          br i1 %guard, label %mid_side, label %h2
        mid_side:
          %unsafe_ld = load float, float* %p, align 4
          br label %h2
        h2:
          %mv = phi float [ %unsafe_ld, %mid_side ], [ 0.0, %m1 ]
          br i1 %c, label %s2, label %m2
        s2:
          %t2 = fadd float %unsafe_ld, %p1
          br label %m2
        m2:
          %p2 = phi float [ %t2, %s2 ], [ %mv, %h2 ]
          ret float %p2
        }
        """
        # Note: valid SSA where conditional side defines value used in s2 only when dominated:
        ir_spec2 = """
        define float @k_spec2(i1 %c, i1 %guard, i32 %x, i32 %y) {
        entry:
          br i1 %c, label %s1, label %m1
        s1:
          %t1 = fadd float 1.0, 2.0
          br label %m1
        m1:
          %p1 = phi float [ %t1, %s1 ], [ 0.0, %entry ]
          br i1 %guard, label %mid_side, label %h2
        mid_side:
          %q = udiv i32 %x, %y
          %qf = sitofp i32 %q to float
          br label %h2
        h2:
          %mv = phi float [ %qf, %mid_side ], [ 0.0, %m1 ]
          br i1 %c, label %s2, label %m2
        s2:
          %t2 = fadd float %mv, %p1
          br label %m2
        m2:
          %p2 = phi float [ %t2, %s2 ], [ %mv, %h2 ]
          ret float %p2
        }
        """
        m_spec = parse(LLVM.Module, ir_spec2)
        @test GPUCompiler.DualScalarSLP.merge_twin_predicate_diamonds!(m_spec.functions["k_spec2"]) == 0
        LLVM.verify(m_spec); dispose(m_spec)

        # 6d. weno_mantissa_batch_rcp! rejects fmul underflow & rejects sinking dependent StoreInst
        ir_weno_uf = """
        declare float @llvm.nvvm.rcp.approx.ftz.f(float)
        declare float @llvm.maximum.f32(float, float)
        define float @k_uf(float %a, float %b, float %c) {
        entry:
          %p0 = call float @llvm.maximum.f32(float %a, float 0x3810000000000000)
          %p1 = call float @llvm.maximum.f32(float %b, float 0x3810000000000000)
          %p2 = call float @llvm.maximum.f32(float %c, float 0x3810000000000000)
          %m0 = fmul float %p0, %p1
          %m1 = fmul float %p1, %p2
          %m2 = fmul float %p2, %p0
          %r0 = call float @llvm.nvvm.rcp.approx.ftz.f(float %m0)
          %r1 = call float @llvm.nvvm.rcp.approx.ftz.f(float %m1)
          %r2 = call float @llvm.nvvm.rcp.approx.ftz.f(float %m2)
          %s1 = fadd float %r0, %r1
          %s2 = fadd float %s1, %r2
          ret float %s2
        }
        """
        m_uf = parse(LLVM.Module, ir_weno_uf)
        r_uf = GPUCompiler.DualScalarSLP.weno_mantissa_batch_rcp!(m_uf; batch_size=3, only_positive_weno=true)
        @test r_uf.batches == 0
        @test r_uf.after == 3
        LLVM.verify(m_uf); dispose(m_uf)

        ir_weno_st = """
        declare float @llvm.nvvm.rcp.approx.ftz.f(float)
        define float @k_wst(float* %out, float %a, float %b, float %c) {
        entry:
          %r0 = call float @llvm.nvvm.rcp.approx.ftz.f(float %a)
          store float %r0, float* %out, align 4
          %r1 = call float @llvm.nvvm.rcp.approx.ftz.f(float %b)
          %r2 = call float @llvm.nvvm.rcp.approx.ftz.f(float %c)
          %s1 = fadd float %r1, %r2
          ret float %s1
        }
        """
        m_wst = parse(LLVM.Module, ir_weno_st)
        r_wst = GPUCompiler.DualScalarSLP.weno_mantissa_batch_rcp!(m_wst; batch_size=3, only_positive_weno=false)
        @test r_wst.batches == 0
        @test r_wst.after == 3
        LLVM.verify(m_wst); dispose(m_wst)

        # 6e. SparseWarpDispatch hoists entry AllocaInsts and multiplies 2D maxntid=(16,16,1) -> 256
        ir_sp2d = """
        define ptx_kernel void @k_sp2d(float* %out) #0 {
        entry:
          %slot = alloca float, align 4
          store float 1.0, float* %slot, align 4
          %v = load float, float* %slot, align 4
          store float %v, float* %out, align 4
          ret void
        }
        attributes #0 = { "nvvm.maxntid"="16,16,1" }
        """
        m_sp2d = parse(LLVM.Module, ir_sp2d)
        info_sp2d = GPUCompiler.SparseWarpDispatch.inject_sparse_warp_prologue!(m_sp2d; mode=:bitmask_1bit)
        @test info_sp2d.block_size == 256
        @test info_sp2d.warps_per_block == 8
        k_fn = m_sp2d.functions["k_sp2d"]
        bbs_sp = collect(LLVM.blocks(k_fn))
        @test any(ins -> ins isa LLVM.AllocaInst, LLVM.instructions(bbs_sp[1]))
        @test !any(bb -> any(ins -> ins isa LLVM.AllocaInst, LLVM.instructions(bb)), bbs_sp[2:end])
        LLVM.verify(m_sp2d); dispose(m_sp2d)

        # 6f. outline_post_early_exit_body! rejects non-empty ret_bb (e.g. PHI/tail-merged store)
        body_adds = join(["  %v$(i) = fadd float %x, $(Float32(i))\n" for i in 1:10])
        ir_out = """
        define void @k_out_phi(i1 %c1, i1 %c2, i1 %c3, float %x, float* %out) {
        entry:
          br i1 %c1, label %ret_bb, label %chk2
        chk2:
          br i1 %c2, label %ret_bb, label %chk3
        chk3:
          br i1 %c3, label %ret_bb, label %b1
        b1:
          br label %b2
        b2:
          br label %b3
        b3:
          br label %b4
        b4:
          br label %b5
        b5:
          br label %b6
        b6:
        $(body_adds)  br label %ret_bb
        ret_bb:
          %rv = phi float [ 0.0, %entry ], [ 1.0, %chk2 ], [ 2.0, %chk3 ], [ %v10, %b6 ]
          store float %rv, float* %out, align 4
          ret void
        }
        """
        m_out = parse(LLVM.Module, ir_out)
        @test GPUCompiler.outline_post_early_exit_body!(m_out, m_out.functions["k_out_phi"];
                                                        min_insts=5, min_frac=0.1) === nothing
        LLVM.verify(m_out); dispose(m_out)
    end
end

@testset "CGridConstant and clustersize" begin
    @test hash(PTXCompilerTarget(cap=v"9.0")) !=
          hash(PTXCompilerTarget(cap=v"9.0", clustersize=(2, 1, 1)))
    @test hash(PTXCompilerTarget(cap=v"9.0", clustersize=2)) !=
          hash(PTXCompilerTarget(cap=v"9.0", clustersize=4))

    mod = @eval module $(gensym())
        using GPUCompiler: CGridConstant, grid_constant_pointer
        struct TensorDesc
            w::NTuple{16, UInt64}
        end
        struct BigParam
            v::NTuple{8, Float32}
        end
        function kernel_gc(out::Ptr{UInt64}, desc::CGridConstant{TensorDesc})
            unsafe_store!(out, grid_constant_pointer(desc))
            return
        end
        function kernel_gc_and_byval(out::Ptr{UInt64}, outf::Ptr{Float32},
                                     desc::CGridConstant{TensorDesc}, bp::BigParam, idx::Int)
            unsafe_store!(out, grid_constant_pointer(desc))
            unsafe_store!(outf, @inbounds bp.v[idx])
            return
        end
    end

    ir_gc = sprint(io -> PTX.code_llvm(io, mod.kernel_gc,
                                       Tuple{Ptr{UInt64}, CGridConstant{mod.TensorDesc}};
                                       backend, cap=v"9.0", ptx=v"8.0",
                                       clustersize=(2, 2, 1),
                                       kernel=true, raw=true, dump_module=true))
    @test occursin("\"nvvm.grid_constant\"", ir_gc)
    @test occursin("byval(", ir_gc)
    @test occursin("align 64", ir_gc)
    @test occursin("ptrtoint", ir_gc)
    @test !occursin("grid_constant.placeholder", ir_gc)
    @test occursin("\"nvvm.cluster_dim\"=\"2,2,1\"", ir_gc)

    # Combined CGridConstant + normal byval aggregate (read_byval_in_place! -> lower_grid_constant_pointers!)
    ir_mix = sprint(io -> PTX.code_llvm(io, mod.kernel_gc_and_byval,
                                        Tuple{Ptr{UInt64}, Ptr{Float32}, CGridConstant{mod.TensorDesc}, mod.BigParam, Int};
                                        backend, cap=v"9.0", ptx=v"8.0",
                                        kernel=true, raw=true, dump_module=true))
    @test occursin("\"nvvm.grid_constant\"", ir_mix)
    @test !occursin("grid_constant.placeholder", ir_mix)
    @test occursin("ptrtoint", ir_mix)
end

end
end # NVPTX in LLVM.backends()

end
end # backend
