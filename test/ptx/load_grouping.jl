using .IRPasses: transform

@testset "stores behind loads" begin
    # the order of the memory accesses in a loop after the pass, named by their first operand
    function order(body; args="ptr addrspace(1) %a, ptr addrspace(1) %b", metadata="", loop=true)
        ir = """
            declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
            declare float @llvm.fabs.f32(float)
            define void @f($args, float %x, float %y, i64 %n, i1 %again) {
            entry:
              br label %body
            body:
            $body
              br i1 $(loop ? "%again" : "false"), label %$(loop ? "body" : "exit"), label %exit
            exit:
              ret void
            }
            $metadata
            """
        _, result = transform((f, am) -> GPUCompiler.group_loads!(f, am[GPUCompiler.LoopInfo]), ir)
        accesses = eachmatch(r"= load (?:volatile |atomic )?\w+, ptr[^%]*%(\w+)|store \w+ (%\w+)|(barrier)\S*\(i32 0|(atomicrmw)", result)
        return join((something(m.captures...) for m in accesses), ' ')
    end
    # two arrays, of which each access knows that it doesn't reach the other
    scopes = """
        !0 = distinct !{!0, !"domain"}
        !1 = distinct !{!1, !0, !"a"}
        !2 = distinct !{!2, !0, !"b"}
        !3 = !{!1}
        !4 = !{!2}
        !5 = !{}
        """
    in_a, in_b = "!alias.scope !3, !noalias !4", "!alias.scope !4, !noalias !3"

    update = """
        %la = load float, ptr addrspace(1) %a, align 4, $in_a
        %va = fadd float %la, %x
        store float %va, ptr addrspace(1) %a, align 4, $in_a
        """
    second(between="") = """
        $between
        %lb = load float, ptr addrspace(1) %b, align 4, $in_b
        %vb = fadd float %lb, %x
        store float %vb, ptr addrspace(1) %b, align 4, $in_b
        """
    @test order(update * second(); metadata=scopes) == "a b %va %vb"
    # a kernel that does this once has other threads to run in the meantime
    @test order(update * second(); metadata=scopes, loop=false) == "a %va b %vb"
    # nothing is known about the arrays
    unknown(body) = replace(body, ", $in_a" => "", ", $in_b" => "")
    @test order(unknown(update * second())) == "a %va b %vb"
    # other threads can see the order of these
    for (between, name) in ("call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)" => "barrier",
                            "%old = atomicrmw add ptr addrspace(1) %b, i32 1 monotonic" => "atomicrmw",
                            "fence release" => "", "%w = load volatile float, ptr addrspace(1) %b, $in_b" => "b",
                            "%w = load atomic float, ptr addrspace(1) %b monotonic, align 4, $in_b" => "b")
        @test order(update * second(between); metadata=scopes) == replace("a %va $name b %vb", "  " => ' ')
    end
    @test order(update * second("%z = call float @llvm.fabs.f32(float %y)"); metadata=scopes) == "a b %va %vb"

    # one array, at distances that are known or not
    levels(distance, T="float") = """
        store float %x, ptr addrspace(1) %a, align 4
        %p = getelementptr inbounds i8, ptr addrspace(1) %a, i64 $distance
        %l = load $T, ptr addrspace(1) %p, align 4
        store float %y, ptr addrspace(1) %b, align 4
        """
    @test order(levels(4)) == "p %x %y"
    @test order(levels(-4)) == "p %x %y"
    @test order(levels(2)) == "%x p %y"
    @test order(levels(0)) == "%x p %y"
    @test order(levels(-4, "double")) == "%x p %y"
    @test order(levels("%n")) == "%x p %y"

    # memory that nobody writes, and memory of another kind
    constant = """
        store float %x, ptr addrspace(1) %a, align 4
        %l = load float, ptr addrspace(1) %b, align 4, !invariant.load !5
        """
    @test order(constant; metadata=scopes) == "b %x"
    other(space) = order("""
        store float %x, ptr addrspace(1) %a, align 4
        %l = load float, ptr addrspace($space) %b, align 4
        """; args="ptr addrspace(1) %a, ptr addrspace($space) %b")
    @test other(3) == "b %x"
    @test other(0) == "%x b"

    # the last of two stores to one place stays the last, and neither passes a load of it
    twice = """
        store float %x, ptr addrspace(1) %a, align 4, $in_a
        store float %y, ptr addrspace(1) %a, align 4, $in_a
        %lb = load float, ptr addrspace(1) %b, align 4, $in_b
        """
    @test order(twice; metadata=scopes) == "b %x %y"
    @test order(twice * "%la = load float, ptr addrspace(1) %a, align 4, $in_a\n"; metadata=scopes) == "b %x %y a"
end

@testset "loads of a loop" begin
    scopes = """
        !0 = distinct !{!0, !"domain"}
        !1 = distinct !{!1, !0, !"a"}
        !2 = distinct !{!2, !0, !"b"}
        !3 = !{!1}
        !4 = !{!2}
        """
    in_a, in_b = "!alias.scope !3, !noalias !4", "!alias.scope !4, !noalias !3"

    # the instructions of the loop's body, named by their results
    function order(body; hoist=true)
        ir = """
            declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
            declare void @f(float)
            define void @kernel(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(3) %s, i64 %n, float %x) {
            entry:
              br label %loop
            loop:
              %k = phi i64 [ 0, %entry ], [ %next, %loop ]
              %carried = phi float [ %x, %entry ], [ %last, %loop ]
              %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %k
              %la = load float, ptr addrspace(1) %pa, align 4, $in_a
              %q = fdiv float %la, %carried
              $body
              %next = add i64 %k, 1
              %done = icmp eq i64 %next, %n
              br i1 %done, label %exit, label %loop
            exit:
              ret void
            }
            $scopes
            """
        changed, result = transform((f, am) -> GPUCompiler.group_loads!(f, am[GPUCompiler.LoopInfo]; hoist), ir)
        loop = match(r"\nloop:.*?\n(.*?)br i1"s, result)[1]
        names = [m[1] === nothing ? m[2] : m[1] for m in eachmatch(r"^\s+(?:%(\w+) =|(store|call|fence))"m, loop)]
        return changed, join(filter(!in(("k", "carried", "next", "done")), names), ' ')
    end
    load_b = """
        %i = add i64 %k, 7
        %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %i
        %last = load float, ptr addrspace(1) %pb, align 4, $in_b
        """
    # a load takes the computation of its address along
    @test order(load_b) == (true, "pa la i pb last q")
    @test order(load_b; hoist=false) == (false, "pa la q i pb last")
    # past stores to other memory, but no others
    store(metadata) = "store float %q, ptr addrspace(1) %pa, align 4$metadata\n"
    @test order(store(", $in_a") * load_b) == (true, "pa la i pb last q store")
    @test order(store("") * load_b) == (false, "pa la q store i pb last")
    # past nothing that orders memory or that may not return
    for inst in ("fence acquire", "call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)", "call void @f(float %q)")
        @test order(inst * "\n" * load_b) == (false, "pa la q $(first(split(inst))) i pb last")
    end
    # an index that is hidden behind assembly comes along, unless the assembly does more than compute
    hidden(assembly, attributes) = """
        %n32 = trunc i64 %k to i32
        %h = call i32 asm $assembly(i32 %n32) $attributes
        %i = zext i32 %h to i64
        %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %i
        %last = load float, ptr addrspace(1) %pb, align 4, $in_b
        """
    copied = "\"mov.b32 \$0, \$1;\", \"=r,r\""
    @test order(hidden(copied, "nounwind memory(none)")) == (true, "pa la n32 h i pb last q")
    @test order(hidden(copied, "nounwind")) == (false, "pa la q n32 h i pb last")
    @test order(hidden("sideeffect " * copied, "nounwind memory(none)")) == (false, "pa la q n32 h i pb last")
    # nor does it keep other loads behind it
    between(assembly, attributes) = "%h = call i32 asm $assembly(i32 7) $attributes\n" * load_b
    @test order(between(copied, "nounwind memory(none)")) == (true, "pa la i pb last q h")
    @test order(between(copied, "nounwind")) == (false, "pa la q h i pb last")
    @test order(between("sideeffect " * copied, "nounwind memory(none)")) == (false, "pa la q h i pb last")
    # an address that depends on data stays where it is
    @test order("""
        %i = fptosi float %q to i64
        %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %i
        %last = load float, ptr addrspace(1) %pb, align 4, $in_b
        """) == (false, "pa la q i pb last")
    @test order("""
        %pi = getelementptr inbounds i64, ptr addrspace(1) %b, i64 %k
        %i = load i64, ptr addrspace(1) %pi, align 8, $in_b
        %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %i
        %last = load float, ptr addrspace(1) %pb, align 4, $in_b
        """) == (true, "pa la pi i pb last q")
    # neither do loads that others can see, or that don't take long
    @test order(replace(load_b, "load" => "load volatile")) == (false, "pa la q i pb last")
    @test order(replace(load_b, "addrspace(1) %b" => "addrspace(3) %s", "addrspace(1)" => "addrspace(3)")) ==
          (false, "pa la q i pb last")
end
