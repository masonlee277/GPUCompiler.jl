@testset "32-bit integers" begin
    mod = @eval module $(gensym())
        using LLVM.Interop
        using Core: LLVMPtr
        const Ptr32 = LLVMPtr{Float32,1}
        # a loop to a size that is passed to the kernel, which is also compared with
        function count!(a::Ptr32, n::Int, m::Int)
            x = 0f0
            k = 1
            while k <= n
                x += k > m ? Float32(k) : 2f0
                k += 1
            end
            unsafe_store!(a, x)
            return
        end
        # this product doesn't fit
        function large!(a::Ptr32, n::Int, m::Int)
            unsafe_store!(a, n * m > 7 ? 1f0 : 2f0)
            return
        end
        # the same conversion from 64 and from 32 bits
        function converted!(a::Ptr32, n::Int, m::Int)
            unsafe_store!(a, Float32(n) * 3f0 - (Float32(n % Int32) * 3f0 + 1f0))
            return
        end
        # minima, maxima and conversions
        function clamped!(a::Ptr32, n::Int, m::Int)
            unsafe_store!(a, Float32(min(n, m) - max(n, 0)))
            return
        end
    end
    arguments = Tuple{mod.Ptr32,Int,Int}
    code(f; small_integers=[(3, 0), (4, 0)], kwargs...) =
        sprint(io -> PTX.code_llvm(io, f, arguments; kernel=true, raw=true, cap=v"9.0",
                                   ptx=v"8.0", small_integers, kwargs...))
    wide(ir) = count(r"= (icmp|add|sub|mul|sitofp|phi|select)[^\n]* i64 ", ir)

    @test wide(code(mod.count!)) == 0
    @test wide(code(mod.clamped!)) == 0
    @test occursin(r"icmp \w+ i64", code(mod.large!))

    # the back-end would only convert once if both were from 32 bits, and fuse other products
    @test occursin("sitofp i64", code(mod.converted!))

    # only if both sizes are known to be small
    @test occursin(r"icmp \w+ i64", code(mod.count!; small_integers=[(3, 0)]))
    @test wide(code(mod.count!; small_integers=nothing)) > 0
    @test wide(code(mod.count!; disable="F56")) > 0
end

@testset "integers without a value" begin
    # LLVM makes them for variables that aren't set on every path, and for addresses
    kernel(value) = """
        @memory = external addrspace(3) global i8
        declare i64 @llvm.smin.i64(i64, i64)
        define void @kernel({ i64 } %state, i8* %a, i64 %n, i64 %m) {
        top:
          %less = icmp slt i64 %n, %m
          br i1 %less, label %then, label %join
        then:
          %sum = add i64 %n, %m
          br label %join
        join:
          %x = phi i64 [ $value, %top ], [ %sum, %then ]
          %y = phi i64 [ $value, %top ], [ %sum, %then ]
          %least = call i64 @llvm.smin.i64(i64 %x, i64 %m)
          %found = icmp slt i64 %least, %n
          %low = trunc i64 %y to i32
          %seven = icmp eq i32 %low, 7
          %either = or i1 %found, %seven
          %stored = zext i1 %either to i8
          %p = getelementptr i8, i8* %a, i64 %x
          store i8 %stored, i8* %p
          %compared = icmp slt i64 %n, $value
          %also_stored = zext i1 %compared to i8
          store i8 %also_stored, i8* %a
          ret void
        }"""
    f(a, n, m) = nothing
    job, _ = PTX.create_job(f, Tuple{Core.LLVMPtr{Int8,1},Int,Int}; kernel=true, cap=v"9.0",
                            ptx=v"8.0", small_integers=[(3, 0), (4, 0)], argument_reach=[(2, 0, 31)])
    JuliaContext() do ctx
        # (with or without the type that pointers point to, depending on the version of LLVM)
        pointer_to(space) = string(LLVM.PointerType(LLVM.Int8Type(), space))
        function transformed(pass!, ir)
            mod = parse(LLVM.Module, replace(ir, "i8*" => pointer_to(1)))
            mod.datalayout = GPUCompiler.llvm_datalayout(job.config.target)
            pass!(job, mod, "kernel")
            LLVM.verify(mod)
            ir = string(mod)
            LLVM.dispose(mod)
            return ir
        end
        for value in ("undef", "poison", "ptrtoint ($(pointer_to(3)) @memory to i64)")
            ir = transformed(GPUCompiler.demote_integers!, kernel(value))
            @test occursin("icmp slt i32 ", ir)     # the two sizes
            @test occursin("phi i32 ", ir)          # only the lower half is needed
            @test occursin("icmp slt i64 %least", ir)
            ir = transformed(GPUCompiler.narrow_argument_offsets!, kernel(value))
            @test occursin("trunc i64 %x to i32", ir)
        end

        # the lower half of a frozen value
        ir = transformed(GPUCompiler.demote_integers!, """
            define void @kernel({ i64 } %state, i8* %a, i64 %n, i64 %m) {
              %frozen = freeze i64 %n
              %low = trunc i64 %frozen to i8
              store i8 %low, i8* %a
              ret void
            }""")
        @test occursin("freeze i32 ", ir)
    end
end
