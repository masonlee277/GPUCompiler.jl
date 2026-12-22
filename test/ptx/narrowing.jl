@testset "32-bit array offsets" begin
    mod = @eval module $(gensym())
        using LLVM.Interop
        using Core: LLVMPtr
        const Ptr32 = LLVMPtr{Float32,1}
        # two stencils with the same strides, in arrays that only differ in their address
        function stencil(a::Ptr32, b::Ptr32, i::Int, j::Int, stride::Int)
            n = i + stride * j
            unsafe_store!(a, unsafe_load(b, n + 1) - unsafe_load(b, n - 1), n)
            return
        end
        # an index that Julia computes in 32 bits
        function narrow(a::Ptr32, i::Int32, j::Int32, stride::Int32)
            unsafe_store!(a, 1f0, Int(i) + Int(stride) * Int(j))
            return
        end
        # multiples of the element size are all that is known about the offset
        function column(a::Ptr32, b::Ptr32, i::Int, stride::Int, n::Int)
            for k in 0:n-1
                unsafe_store!(a, unsafe_load(b, i + stride * k), i + stride * k)
            end
            return
        end
    end
    pointers = Tuple{mod.Ptr32, mod.Ptr32, Int, Int, Int}
    reach(bits) = [(2, 0, bits), (3, 0, bits)]
    code(f, tt; bits, cap=v"9.0", kwargs...) =
        sprint(io -> PTX.code_llvm(io, f, tt; kernel=true, raw=true, cap, ptx=v"8.0",
                                   argument_reach=reach(bits), kwargs...))

    # every array adds the same 32-bit index, and constants are immediate offsets
    ir = code(mod.stencil, pointers; bits=33)
    @test count(r"mul i32", ir) == 1
    @test !occursin(r"mul (nsw |nuw )*i64", ir)
    @test count("mov.b32", ir) == 1
    @test count(r"sext i32 .* to i64", ir) == 1
    @test count(r"getelementptr i32, i32 addrspace\(1\)\* .*, i64 %", ir) == 2

    # 32 bits aren't enough to count the elements of larger arrays
    @test occursin("mul i64", code(mod.stencil, pointers; bits=34))
    @test code(mod.stencil, pointers; bits=36) ==
          sprint(io -> PTX.code_llvm(io, mod.stencil, pointers; kernel=true, raw=true, cap=v"9.0", ptx=v"8.0"))

    # neither are they if the pass is disabled
    @test code(mod.stencil, pointers; bits=33, disable="F19, F56") ==
          code(mod.stencil, pointers; bits=36, disable="F56")

    # Turing adds a byte offset in the load or store, which has to be signed below 2 GiB, as the
    # indices could be negative, and isn't used above that
    ir = code(mod.stencil, pointers; bits=31, cap=v"7.5")
    @test count(r"getelementptr i8, i8 addrspace\(1\)\* .*, i64 %", ir) == 2
    ir = code(mod.stencil, pointers; bits=32, cap=v"7.5")
    @test !occursin(r"getelementptr i8, i8 addrspace\(1\)\* .*, i64 %", ir)
    @test count(r"getelementptr i32, i32 addrspace\(1\)\* .*, i64 %", ir) == 2

    # a product of 32-bit integers is only known modulo 2^32 elements
    ir = code(mod.narrow, Tuple{mod.Ptr32, Int32, Int32, Int32}; bits=33)
    @test count(r"mul i32", ir) == 1
    @test !occursin("i64 -", ir) || occursin("i64 -4", ir)

    # in a loop, Turing steps the offset that both arrays share
    ir = code(mod.column, pointers; bits=31, cap=v"7.5")
    @test occursin(r"phi i64", ir)
    @test count("mov.b64", ir) == 1
end
