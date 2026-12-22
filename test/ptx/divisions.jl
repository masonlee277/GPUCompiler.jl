using GPUCompiler: share_exact_divisions!, skip_division_scaling!

@testset "divisor that is a quotient" begin
    # the inner division is replaced first, while the outer one is still to be done
    for mode in (:div_rn, :rcp_2nr, :rcp_2nr_markstein, :rcp_2nr_all, :rcp_2nr_markstein_all)
        _, ir = transform_function("""
            define float @f(float %a, float %b, float %c) {
              %inner = fdiv float %b, %c
              %other = fdiv float %a, %c
              %outer = fdiv float %a, %inner
              %again = fdiv float %other, %inner
              %s = fadd float %outer, %again
              ret float %s
            }""") do f
            GPUCompiler.shared_divisor_recip!(LLVM.parent(f), mode)
        end
        mode in (:rcp_2nr_all, :rcp_2nr_markstein_all) && @test !occursin("fdiv", ir)
    end
end

@testset "exact shared division" begin
    divide(ir; kwargs...) = transform_function(f -> share_exact_divisions!(f; kwargs...), ir)
    shared = """
        define float @f(float %a, float %b, float %d) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %d
          %s = fadd float %x, %y
          ret float %s
        }"""
    n, ir = divide(shared)
    @test n == 2
    @test occurrences(r"call float @llvm.nvvm.rcp.approx.ftz.f", ir) == 1
    # out of range operands still take the original division
    @test occurrences(r"= fdiv ", ir) == 2
    n, ir = divide(shared; share=false)
    @test n == 0

    # nothing to check if the operands are known to be in range
    n, ir = divide("""
        define float @f(float %a, float %d) {
          %a1 = call float @llvm.maxnum.f32(float %a, float 1.0)
          %a2 = call float @llvm.minnum.f32(float %a1, float 1024.0)
          %d1 = call float @llvm.maxnum.f32(float %d, float 1.0)
          %d2 = call float @llvm.minnum.f32(float %d1, float 1024.0)
          %x = fdiv float %a2, %d2
          ret float %x
        }
        declare float @llvm.maxnum.f32(float, float)
        declare float @llvm.minnum.f32(float, float)""")
    @test n == 1
    @test !occursin("fdiv", ir) && !occursin("br i1", ir)

    # a check for each division would cost what sharing the reciprocal saves
    with_store = """
        define void @f(float* noalias %p, float* noalias %q, float %d) {
          %a = load float, float* %p
          %x = fdiv float %a, %d
          store float %x, float* %p
          %b = load float, float* %q
          %y = fdiv float %b, %d
          store float %y, float* %q
          ret void
        }"""
    n, ir = divide(with_store)
    @test n == 0
    # what uses a quotient, but not memory, can wait for the others
    n, ir = divide("""
        define void @f(float* %p, float* %q, float %a, float %b, float %d, float %e) {
          %x = fdiv float %a, %d
          %u = fdiv float %a, %e
          %z = fadd float %x, %u
          %y = fdiv float %b, %d
          %v = fdiv float %b, %e
          store float %z, float* %p
          %w = fadd float %y, %v
          store float %w, float* %q
          ret void
        }""")
    @test n == 4
    @test occurrences(r"call float @llvm.nvvm.rcp.approx.ftz.f", ir) == 2
    @test occurrences(r"br i1", ir) == 1
    # a division by a quotient has to come later
    n, ir = divide("""
        define float @f(float %a, float %b, float %d) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %d
          %z = fdiv float %x, %y
          %w = fdiv float %d, %y
          %s = fadd float %z, %w
          ret float %s
        }""")
    @test n == 4
    @test occurrences(r"br i1", ir) == 2

    # a product that is fused into a sum stays in its block
    n, ir = divide("""
        define float @f(float %a, float %b, float %d) {
          %p = fmul float %a, %b
          %n = fneg float %p
          %x = fdiv float %a, %d
          %s = fadd float %x, %p
          %y = fdiv float %b, %d
          %t = fadd float %y, %n
          %r = fsub float %s, %t
          ret float %r
        }""")
    @test n == 2
    rest = last(split(ir, r"\n\d*:"))
    @test occurrences("= fmul float %a, %b", ir) == occurrences("= fmul float %a, %b", rest) == 2
    @test occurrences("= fneg float %", rest) == 1
    # but not if something else uses it, as it isn't fused then
    n, ir = divide("""
        define float @f(float %a, float %b, float %d) {
          %p = fmul float %a, %b
          %x = fdiv float %p, %d
          %y = fdiv float %b, %d
          %s = fadd float %x, %p
          %r = fsub float %s, %y
          ret float %r
        }""")
    @test occurrences("= fmul float %a, %b", ir) == 1

    # fast divisions have a cheaper lowering
    n, ir = divide(replace(shared, "fdiv float" => "fdiv afn float"))
    @test n == 0
end

@testset "division without scaling" begin
    skip(ir) = transform_function(skip_division_scaling!, ir)
    n, ir = skip("""
        define float @f(float %a, float %b, float %d, float %e) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %e
          %z = fdiv float %x, %d
          %s = fadd float %z, %y
          ret float %s
        }""")
    @test n == 3
    # one reciprocal for each divisor, and one check for all of them
    @test occurrences(r"call float @llvm.nvvm.rcp.approx.ftz.f", ir) == 2
    @test occurrences(r"br i1", ir) == 1
    # the other block repeats the divisions, and the sum that quotients are fused into
    @test occurrences(r"= fdiv ", ir) == 3
    @test occurrences(r"= fadd ", ir) == 2
    @test occurrences(r"= phi float", ir) == 1

    # the same for divisions that were lowered already
    n, ir = skip("""
        define float @f(float %a, float %b, float %d) {
          %x = call float @llvm.nvvm.div.full(float %a, float %d)
          %y = call float @llvm.nvvm.div.full(float %b, float %x)
          ret float %y
        }
        declare float @llvm.nvvm.div.full(float, float) memory(none)""")
    @test n == 2
    @test occurrences(r"= call float @llvm.nvvm.div.full", ir) == 2
    @test occurrences(r"= phi float", ir) == 1

    # what comes between two divisions is repeated too, if it uses a quotient
    chain(between) = """
        define float @f(float* %p, float %a, float %d) {
          %x = fdiv float %a, %d
          $between
          %y = fdiv float %u, %a
          ret float %y
        }"""
    n, ir = skip(chain("%u = fadd float %x, 1.0"))
    @test n == 2
    @test occurrences(r"= fadd ", ir) == 2
    # the replaced divisions use the first result, and what follows the merged one
    n, ir = skip("""
        define float @f(float %a, float %d, i1 %again) {
        entry:
          br label %loop
        loop:
          %s = phi float [ %a, %entry ], [ %u, %loop ]
          %x = fdiv float %s, %d
          %u = fadd float %x, 1.0
          %y = fdiv float %u, %a
          %v = fadd float %u, %y
          br i1 %again, label %loop, label %exit
        exit:
          ret float %v
        }""")
    @test n == 2
    # but memory is not accessed with a quotient that may be wrong
    n, ir = skip(chain("%i = fptosi float %x to i64\n%q = getelementptr float, float* %p, i64 %i\n%u = load float, float* %q"))
    @test n == 0

    # one check for divisions in several blocks, wherever they are left
    branches(between) = """
        define float @f(float* %p, float %a, float %b, float %d) {
        entry:
          %x = fdiv float %a, %d
          $between
          %c = fcmp ogt float %x, 1.0
          br i1 %c, label %left, label %right
        left:
          %y = fdiv float %b, %x
          br label %merge
        right:
          %z = fadd float %x, 1.0
          br label %merge
        merge:
          %r = phi float [ %y, %left ], [ %z, %right ]
          ret float %r
        }"""
    n, ir = skip(branches(""))
    @test n == 2
    @test occurrences(r"= fdiv ", ir) == 2
    # the branch and its copy, and a check on each of the two ways out
    @test occurrences(r"br i1 ", ir) == 4
    @test occurrences(r"= fadd ", ir) == 1
    # but nothing is stored twice
    n, ir = skip(branches("store float %a, float* %p"))
    @test n == 0

    # a quotient that is fused into a sum stays in its block
    n, ir = skip("""
        define void @f(float* %p, float* %q, float %a, float %b, float %d) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %d
          %u = load volatile float, float* %p
          %s = fadd float %y, %u
          store float %x, float* %q
          store float %s, float* %p
          ret void
        }""")
    @test n == 0
    n, ir = skip("""
        define void @f(float* %p, float* %q, float %a, float %b, float %d) {
          %x = fdiv float %a, %d
          %y = fdiv float %b, %d
          %s = fadd float %y, %b
          store float %x, float* %q
          store float %s, float* %p
          ret void
        }""")
    @test n == 2
    @test occurrences(r"= fadd ", ir) == 2

    # with `rcp(b)` in place of `1 / b`, the back-end would fuse the product
    reciprocal_and_product(sum) = """
        define float @f(float %a, float %b, float %d) {
          %x = fdiv float 1.0, %b
          %y = fdiv float %a, %d
          %p = fmul float %a, %b
          %s = $sum
          %r = fmul float %s, %y
          ret float %r
        }"""
    @test first(skip(reciprocal_and_product("fadd float %x, %p"))) == 0
    @test first(skip(reciprocal_and_product("fadd float %p, %x"))) == 2
    # dividing by a constant takes one product already
    @test first(skip("define float @f(float %a) {\n %x = fdiv float %a, 3.0\n %y = fdiv float %x, 5.0\n ret float %y\n}")) == 0

    # a single division, or one that flushes subnormals, is left alone
    single = "define float @f(float %a, float %d) {\n %x = fdiv float %a, %d\n ret float %x\n}"
    @test first(skip(single)) == 0
    flushed = replace(chain("%u = fadd float %x, 1.0"), ") {" => ") \"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\" {")
    @test first(skip(flushed)) == 0

    # only if the precision of `div.full` was asked for
    division = @eval module $(gensym())
        kernel(a, b, d) = a / d + b / d
    end
    reciprocals(; kwargs...) = occurrences("rcp.approx.ftz", sprint(io -> PTX.code_native(io, division.kernel, NTuple{3,Float32}; kwargs...)))
    @test reciprocals(prec_div=1) == 0
    @test reciprocals(prec_div=1, disable="") == 1
    @test reciprocals(prec_div=1, disable="F54div") == 0
    @test reciprocals(prec_div=1, disable="F54") == 0
    @test reciprocals(prec_div=2) == 0
    @test reciprocals(prec_div=2, disable="F37") == 0

    # exact divisions of which the operands are known to be in range
    in_range = @eval module $(gensym())
        kernel(a, b) = (Float32(a) + 1f0) / (Float32(b) + 1f0)
    end
    approximations(; kwargs...) = occurrences("rcp.approx.ftz", sprint(io -> PTX.code_native(io, in_range.kernel, NTuple{2,UInt8}; prec_div=2, kwargs...)))
    @test approximations() == 1
    @test approximations(disable="F54range") == 0
    @test approximations(disable="F54") == 0
end
