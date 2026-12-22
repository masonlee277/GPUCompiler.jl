@testset "values that loops need again" begin
    mod = @eval module $(gensym())
        using LLVM.Interop
        using Core: LLVMPtr
        const Ptr32 = LLVMPtr{Float32,1}
        load(p, i) = unsafe_load(p, i, Val(4))
        store!(p, x, i) = unsafe_store!(p, x, i, Val(4))
        @inline function levels(f::F, n::Int) where {F}
            k = 1
            while true
                @inline f(k)
                k += 1
                k <= n || break
            end
            return
        end
        # reads c[k + 1], which is c[k] in the next iteration
        difference(a::Ptr32, c::Ptr32, n::Int) =
            levels(k -> store!(a, load(c, k + 1) - load(c, k), k), n)
        # the flux through the upper face of a level is the one through the lower face of the next
        @inline flux(c, k) = (c = load(c, k) + load(c, k - 1); c * c / 3f0)
        divergence(a::Ptr32, c::Ptr32, n::Int) =
            levels(k -> store!(a, flux(c, k + 1) - flux(c, k), k), n)
        # the same, but the back-end fuses a product with the difference of the two fluxes
        @inline product_flux(c, k) = load(c, k) * load(c, k - 1)
        product_divergence(a::Ptr32, c::Ptr32, n::Int) =
            levels(k -> store!(a, product_flux(c, k + 1) - product_flux(c, k), k), n)
        # the same with products that are marked as ones to fuse, which every back-end does
        @inline marked_flux(c, k) = muladd(load(c, k), load(c, k - 1), load(c, k))
        marked_divergence(a::Ptr32, c::Ptr32, n::Int) =
            levels(k -> store!(a, marked_flux(c, k + 1) - marked_flux(c, k), k), n)
        # the first iteration computes a product that a sum before the loop uses as well
        function repeated_product(a::Ptr32, c::Ptr32, n::Int)
            store!(a, load(c, 1) * load(c, 2) + 1f0, 0)
            levels(k -> store!(a, load(c, k) * load(c, k + 1) - 3f0 / (load(c, k + 1) * load(c, k + 2)), k), n)
        end
        # an array that isn't the same one in every iteration
        alternate(a::Ptr32, c::Ptr32, d::Ptr32, n::Int) =
            levels(k -> store!(a, load(ifelse(isodd(k), c, d), 1) - load(c, k), k), n)
        # what one iteration stores is what the next one reads
        accumulate(a::Ptr32, c::Ptr32, n::Int) =
            levels(k -> store!(a, load(a, k - 1) * 3f0 + load(c, k), k), n)
        # c[k + 1] is overwritten before the next iteration reads it
        overwrite(a::Ptr32, c::Ptr32, n::Int) =
            levels(n) do k
                x = load(c, k + 1) - load(c, k)
                store!(c, x, k + 1)
                store!(a, x, k)
            end
        # in the first iteration, the order of the accesses isn't that of the others
        function first_overlap(a::Ptr32, c::Ptr32, n::Int, m::Int)
            k = 1
            while true
                store!(c, 1f0, m)
                x = load(c, k)
                store!(a, x + load(c, k + 1), k)
                m = k + 9
                k += 1
                k <= n || break
            end
            return
        end
        # the first iteration doesn't always load
        function conditional(a::Ptr32, c::Ptr32, n::Int)
            levels(n) do k
                if load(a, k) > 0f0
                    store!(a, load(c, k + 1) - load(c, k), k)
                end
            end
        end
        function synchronized(a::Ptr32, c::Ptr32, n::Int)
            levels(n) do k
                store!(a, load(c, k + 1) - load(c, k), k)
                ccall("llvm.nvvm.barrier0", llvmcall, Cvoid, ())
            end
        end
    end
    Ptr32 = mod.Ptr32
    code(f, tt=Tuple{Ptr32,Ptr32,Int}; alias_classes=[(2, 0, 1), (3, 0, 2)], kwargs...) =
        sprint(io -> PTX.code_llvm(io, f, tt; kernel=true, raw=true, cap=v"9.0", ptx=v"8.0",
                                   alias_classes, kwargs...))
    # what is executed by the loop
    loop_body(ir) = (m = match(r"^(L\w*):.*?br i1 [^\n]*label %\1\b"ms, ir); m === nothing ? "" : m.match)
    loads(ir) = count(r"load float", loop_body(ir))
    phis(ir) = count(r"phi float", loop_body(ir))

    ir = code(mod.difference)
    @test loads(ir) == 1
    @test phis(ir) == 1
    ir = code(mod.divergence)
    @test loads(ir) == 1
    @test count("fmul", loop_body(ir)) <= 2
    # what is left of the products has to be fused as before, so these are computed again
    ir = code(mod.product_divergence)
    @test loads(ir) == 1
    @test count("fmul", loop_body(ir)) == 2
    @test count("fmul", loop_body(code(mod.product_divergence; fma_contraction=false))) == 1
    @test count("fmul", loop_body(code(mod.marked_divergence; fma_contraction=false))) == 2
    @test count("fmul", code(mod.repeated_product)) ==
          count("fmul", code(mod.repeated_product; disable="F73"))
    ir = code(mod.accumulate)
    @test loads(ir) == 1

    ir = code(mod.alternate, Tuple{Ptr32,Ptr32,Ptr32,Int}; alias_classes=[(2, 0, 1), (3, 0, 2), (4, 0, 2)])
    @test loads(ir) == 2

    # nothing is carried past something that could overwrite it
    @test loads(code(mod.difference; alias_classes=nothing)) == 2
    ir = code(mod.overwrite)
    body = loop_body(ir)
    stored = match(r"phi float [^\n]*\[ (%\S+), %(L\w*) \]", body)
    @test loads(ir) == 1 && phis(ir) == 1
    @test stored[2] == match(r"^\w+", body).match && occursin("$(stored[1]) = fsub", body)
    @test loads(code(mod.first_overlap, Tuple{Ptr32,Ptr32,Int,Int})) == 2
    @test phis(code(mod.conditional)) == 0
    @test phis(code(mod.synchronized)) == 0

    @test loads(code(mod.difference; disable="F73")) == 2
end
