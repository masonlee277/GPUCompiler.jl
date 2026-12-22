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
