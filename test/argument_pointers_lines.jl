# One case for each line of the tracing that its reviewer doubted. `may` are the arrays that the address can really reach: the answer has to be unknown, or contain them.
module DoubtfulLines
using GPUCompiler, LLVM, LLVM.IR, Test
const G = GPUCompiler
head(params="ptr %args") = """
define void @kernel($params) {
entry:
  %a = load ptr, ptr %args
  %args_b = getelementptr i8, ptr %args, i64 8
  %b = load ptr, ptr %args_b
  %args_n = getelementptr i8, ptr %args, i64 24
  %n = load i64, ptr %args_n
  %odd = trunc i64 %n to i1
  %a_int = ptrtoint ptr %a to i64
  %b_int = ptrtoint ptr %b to i64
  %distance = sub i64 %b_int, %a_int
"""
function case(label, body, name, may; others="", params="ptr %args", ir=nothing)
    Context(; opaque_pointers=true) do _
        text = ir === nothing ? head(params) * body * "\n  ret void\n}\n" * others : ir
        mod = parse(LLVM.Module, text); verify(mod); k = mod.functions["kernel"]; ps = collect(k.parameters)
        parameters = G.Parameters(ps[1] => (1, [0, 8, 16], true))
        for (i, p) in enumerate(ps[2:end]); i <= length(may.values) && (parameters[p] = (i + 1, may.values[i], false)); end
        answer = try
            pointers = G.ArgumentPointers(mod.datalayout, parameters, k)
            inst = only(i for f in mod.functions for bb in f.blocks for i in bb.instructions if i.name == name)
            set = G.pointers_of(pointers, inst); set === nothing ? :unknown : sort!(collect(set))
        catch err; "THROWS " * first(split(sprint(showerror, err), '\n')); end
        @testset "$label" begin
            @test answer === :unknown || answer isa Vector && issubset(may.set, answer)
        end
    end
end
reach(set...; values=[]) = (; set=collect(set), values)
A, B = (1, 0), (1, 8)
case("control: b through an index is unknown", "  %p = getelementptr i8, ptr %a, i64 %distance", "p", reach(B))
case("control: a plain element is a", "  %p = getelementptr i8, ptr %a, i64 %n", "p", reach(A))
case("null as a base, beside a", "  %g = getelementptr i8, ptr null, i64 %n\n  %p = select i1 %odd, ptr %a, ptr %g", "p", reach(A, :any))
twice = "define internal ptr @g(ptr %x) noinline {\n  %e = getelementptr i8, ptr %x, i64 4\n  store i32 1, ptr %e\n  ret ptr %e\n}\ndefine internal ptr @h(ptr %x) noinline {\n  ret ptr %x\n}\n"
case("a function called directly with a, and by its address with b", "  %x = call ptr @g(ptr %a)\n  %f = select i1 %odd, ptr @g, ptr @h\n  %y = call ptr %f(ptr %b)", "e", reach(A, B); others=twice)
case("the kernel writes its own arguments", "  store ptr %b, ptr %args\n  %p = load ptr, ptr %args", "p", reach(B))
case("a parameter that the caller doesn't know of", "  %p = select i1 %odd, ptr %a, ptr %other", "p", reach(A, :any); params="ptr %args, ptr %other")
case("the kernel calls itself, a pointer by value", "  %again = icmp eq i64 %n, 7\n  br i1 %again, label %more, label %done\nmore:\n  call void @kernel(ptr %args, ptr %b)\n  br label %done\ndone:\n  %p = getelementptr i8, ptr %v, i64 4", "p", reach((2, 0), B); params="ptr %args, ptr %v", )
case("the same, and its parameter is known", "  %again = icmp eq i64 %n, 7\n  br i1 %again, label %more, label %done\nmore:\n  call void @kernel(ptr %args, ptr %b)\n  br label %done\ndone:\n  %p = getelementptr i8, ptr %v, i64 4", "p", reach((2, 0), B; values=[[0]]); params="ptr %args, ptr %v")
case("the distance through shared memory", "  store i64 %distance, ptr addrspace(3) @m\n  %d = load i64, ptr addrspace(3) @m\n  %p = getelementptr i8, ptr %a, i64 %d", "p", reach(B); others="@m = internal addrspace(3) global i64 undef\n")
case("the distance through a variable, taken out by an atomic operation", "  %v = alloca i64\n  store i64 %distance, ptr %v\n  %d = atomicrmw add ptr %v, i64 0 monotonic\n  %p = getelementptr i8, ptr %a, i64 %d", "p", reach(B))
case("the same through shared memory", "  store i64 %distance, ptr addrspace(3) @m\n  %d = atomicrmw xchg ptr addrspace(3) @m, i64 0 monotonic\n  %p = getelementptr i8, ptr %a, i64 %d", "p", reach(B); others="@m = internal addrspace(3) global i64 undef\n")
case("a function without a body and without arguments gives the distance", "  %d = call i64 @far()\n  %p = getelementptr i8, ptr %a, i64 %d", "p", reach(B); others="declare i64 @far()\n")
case("assembly without operands reads the arguments itself", "  %d = call i64 asm \"{ .reg .b64 x, y; ld.param.u64 x, [kernel_param_0]; ld.param.u64 y, [kernel_param_0+8]; sub.s64 \$0, y, x; }\", \"=l\"()\n  %p = getelementptr i8, ptr %a, i64 %d", "p", reach(B))
case("arguments in space 4 (as on AMD), read at running places", "", "p", reach(B); ir="""
define void @kernel(ptr addrspace(4) %args) {
  %a = load ptr, ptr addrspace(4) %args
  %args_n = getelementptr i8, ptr addrspace(4) %args, i64 24
  %n = load i64, ptr addrspace(4) %args_n
  %i = and i64 %n, 1
  %j = xor i64 %i, 1
  %pi = getelementptr i64, ptr addrspace(4) %args, i64 %i
  %pj = getelementptr i64, ptr addrspace(4) %args, i64 %j
  %x = load i64, ptr addrspace(4) %pi
  %y = load i64, ptr addrspace(4) %pj
  %d = sub i64 %x, %y
  %p = getelementptr i8, ptr %a, i64 %d
  ret void
}""")
case("the same with a cast of the arguments", "  %q = addrspacecast ptr %args to ptr addrspace(4)\n  %i = and i64 %n, 1\n  %j = xor i64 %i, 1\n  %pi = getelementptr i64, ptr addrspace(4) %q, i64 %i\n  %pj = getelementptr i64, ptr addrspace(4) %q, i64 %j\n  %x = load i64, ptr addrspace(4) %pi\n  %y = load i64, ptr addrspace(4) %pj\n  %d = sub i64 %x, %y\n  %p = getelementptr i8, ptr %a, i64 %d", "p", reach(B))
case("a question about a function that the kernel doesn't call", "", "e", reach(:any); others="define ptr @stranger(ptr %x) {\n  %e = getelementptr i8, ptr %x, i64 4\n  ret ptr %e\n}\n")
case("a variable that is read before it is written, in a loop", "  %v = alloca ptr\n  br label %loop\nloop:\n  %k = phi i64 [ 0, %entry ], [ %k2, %loop ]\n  %w = phi ptr [ %a, %entry ], [ %b, %loop ]\n  %p = load ptr, ptr %v\n  store ptr %w, ptr %v\n  %k2 = add i64 %k, 1\n  %z = icmp slt i64 %k2, %n\n  br i1 %z, label %loop, label %done\ndone:", "p", reach(A, B))
case("two halves of a variable swapped by whole stores", "  %v = alloca [2 x ptr]\n  %v1 = getelementptr i8, ptr %v, i64 8\n  store ptr %a, ptr %v\n  store ptr %b, ptr %v1\n  %x = load { ptr, ptr }, ptr %v\n  %p = extractvalue { ptr, ptr } %x, 1", "p", reach(B))
case("a struct that comes round a loop with its fields exchanged", "  %s0 = insertvalue { ptr, ptr } undef, ptr %a, 0\n  %s1 = insertvalue { ptr, ptr } %s0, ptr %b, 1\n  br label %loop\nloop:\n  %k = phi i64 [ 0, %entry ], [ %k2, %loop ]\n  %s = phi { ptr, ptr } [ %s1, %entry ], [ %t1, %loop ]\n  %p = extractvalue { ptr, ptr } %s, 0\n  %q = extractvalue { ptr, ptr } %s, 1\n  %t0 = insertvalue { ptr, ptr } undef, ptr %q, 0\n  %t1 = insertvalue { ptr, ptr } %t0, ptr %p, 1\n  %k2 = add i64 %k, 1\n  %z = icmp slt i64 %k2, %n\n  br i1 %z, label %loop, label %done\ndone:", "p", reach(A, B))
# `g` is only called directly, but one of its callers is reached by its address only, so nobody has counted that call
through = "define internal ptr @g(ptr %x, i64 %i) noinline {\n  %e = getelementptr i8, ptr %x, i64 %i\n  store i32 1, ptr %e\n  ret ptr %e\n}\ndefine internal ptr @h1(ptr %x, i64 %i) noinline {\n  %r = call ptr @g(ptr %x, i64 %i)\n  ret ptr %r\n}\ndefine internal ptr @h2(ptr %x, i64 %i) noinline {\n  ret ptr %x\n}\n"
case("g(a) here, and g(b) in a function that is called by its address", "  %x = call ptr @g(ptr %a, i64 4)\n  %f = select i1 %odd, ptr @h1, ptr @h2\n  %y = call ptr %f(ptr %b, i64 4)", "e", reach(A, B); others=through)
case("the same for an index: g(a, 4) here, g(a, distance) there", "  %x = call ptr @g(ptr %a, i64 4)\n  %f = select i1 %odd, ptr @h1, ptr @h2\n  %y = call ptr %f(ptr %a, i64 %distance)", "e", reach(A, B); others=through)
case("control: g(a) and g(b), both in functions that the kernel calls", "  %x = call ptr @g(ptr %a, i64 4)\n  %y = call ptr @h1(ptr %b, i64 4)", "e", reach(A, B); others=through)
end
