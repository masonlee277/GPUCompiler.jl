# The tracing of `ArgumentPointers` against what really happens. Random programs compute addresses in many ways and store
# a number of their own through each. They run on this processor. Then the array in which a number is found has to be in
# the set that the tracing gives for that store, unless its answer is "unknown". With `numbers`, a number in the arguments
# may be an address, too.
module RandomPrograms
using GPUCompiler, LLVM, LLVM.IR, Random, Test
const G = GPUCompiler
const NUMBERS = Ref(false)
const BYTES = 8192; const IDS = Ref(0)
const SLOTS = (a = 0, b = 8, c = 16)       # 24: a small number, 32: the table of addresses, 40: a table of small numbers, 48: the address of %d as a number
function program(r)
    code = String[]; n = Ref(0); new() = "%v$(n[] += 1)"; adr = String[]; small = ["%n"]; stores = 0
    put(rest...) = (v = new(); push!(code, "$v = " * string(rest...)); v)
    load(at, T="i64") = (p = put("getelementptr i8, i8* %args, i64 $at"); q = put("bitcast i8* $p to $T*"); put("load $T, $T* $q, align 8"))
    A() = rand(r) < .6 ? adr[max(1, end - rand(r, 0:4))] : rand(r, adr); N() = rand(r, small)
    pointer(x) = put("inttoptr i64 $x to i8*"); number(p) = put("ptrtoint i8* $p to i64")
    store(x) = (IDS[] += 1; p = put("inttoptr i64 $x to i32*"); push!(code, "store i32 $(IDS[]), i32* $p, align 4"))
    function step()
        k = rand(r, NUMBERS[] ? (1:27) : (1:24)); x = A(); keep(v) = push!(adr, v)
        k == 1 && return keep(number(put("getelementptr i8, i8* $(pointer(x)), i64 $(put("shl i64 $(N()), 2"))")))
        k == 2 && return keep(put("add i64 $x, $(4rand(r, -6:6))"))
        k == 3 && return keep(put("add i64 $(put("shl i64 $(N()), 2")), $x"))
        k == 4 && return keep(put("select i1 $(rand(r, ("%q", "%q2"))), i64 $x, i64 $(A())"))
        k == 5 && return keep(put("add i64 $x, $(put("sub i64 $(A()), $x"))"))                                      # there by the distance
        k == 6 && (d = put("ashr i64 $(put("sub i64 $(A()), $x")), 2"); return keep(put("add i64 $x, $(put("shl i64 $d, 2"))")))
        k == 7 && return keep(put("and i64 $x, -4"))
        k == 8 && return keep(load(rand(r, values(SLOTS))))
        k == 9 && (i = put("urem i64 $(N()), 3"); return keep(load(put("shl i64 $i, 3"))))                            # one of the arrays, by a running index
        k == 10 && (i = put("urem i64 $(N()), 4"); q = put("getelementptr i64, i64* %table, i64 $i"); return keep(put("load i64, i64* $q, align 8")))
        k == 11 && (i = put("urem i64 $(N()), 4"); q = put("getelementptr i64, i64* %numbers, i64 $i"); v = put("load i64, i64* $q, align 8"); return push!(small, v))
        k == 12 && (i = put("urem i64 $(N()), 2"); p = put("getelementptr [2 x i64], [2 x i64]* %stack, i64 0, i64 $i"); push!(code, "store i64 $x, i64* $(put("getelementptr [2 x i64], [2 x i64]* %stack, i64 0, i64 0")), align 8", "store i64 $(A()), i64* $(put("getelementptr [2 x i64], [2 x i64]* %stack, i64 0, i64 1")), align 8"); return keep(put("load i64, i64* $p, align 8")))
        k == 13 && (lo = put("trunc i64 $x to i32"); hi = put("trunc i64 $(put("lshr i64 $x, 32")) to i32"); return keep(put("or i64 $(put("shl i64 $(put("zext i32 $hi to i64")), 32")), $(put("zext i32 $lo to i64"))")))
        k == 14 && (s = put("insertvalue { i64, i64 } undef, i64 $x, 0"); s = put("insertvalue { i64, i64 } $s, i64 $(A()), 1"); return keep(put("extractvalue { i64, i64 } $s, $(rand(r, 0:1))")))
        k == 15 && (s = put("insertelement <2 x i64> undef, i64 $x, i32 0"); s = put("insertelement <2 x i64> $s, i64 $(A()), i32 1"); return keep(put("extractelement <2 x i64> $s, i64 $(put("and i64 $(N()), 1"))")))
        k == 16 && (o = rand(r, (0, 8)); p = put("getelementptr i8, i8* %args, i64 $o"); q = put("bitcast i8* $p to <2 x i64>*"); s = put("load <2 x i64>, <2 x i64>* $q, align 8"); return keep(put("extractelement <2 x i64> $s, i32 $(rand(r, 0:1))")))
        k == 17 && return keep(number(put("call i8* @move(i8* $(pointer(x)), i64 $(N()))")))
        k == 18 && (IDS[] += 1; return keep(put("call i64 @pick(i64 $x, i64 $(A()), i1 %q, i8* $(rand(r) < .5 ? "%args" : put("getelementptr i8, i8* %args, i64 8")), i32 $(IDS[]))")))
        k == 19 && return push!(small, put(rand(r) < .5 ? "and i64 $(N()), 7" : "lshr i64 $(N()), 1"))
        k == 20 && return keep(put("call i64 @llvm.umax.i64(i64 $x, i64 $(put("add i64 $x, 4")))"))
        k == 21 && (push!(code, "store i64 $x, i64* %cell, align 8"); return keep(put("atomicrmw xchg i64* %cell, i64 $(A()) monotonic")))
        k == 22 && (d = put("bitcast i64 $x to double"); return keep(put("bitcast double $(put("select i1 %q, double $d, double $(put("bitcast i64 $(A()) to double"))")) to i64")))
        k == 23 && return keep(put("freeze i64 $x"))
        k == 24 && (f = put("lshr i64 $x, 2"); return keep(put("shl i64 $f, 2")))
        k == 25 && return keep(load(48))
        k == 26 && return keep(put("select i1 %q, i64 $x, i64 $(load(48))"))
        k == 27 && return keep(number(put("select i1 %q2, i8* $(pointer(x)), i8* $(pointer(load(48)))")))
    end
    append!(adr, [load(s) for s in values(SLOTS)])
    for part in 1:rand(r, 1:3)
        foreach(_ -> step(), 1:rand(r, 2:7)); foreach(_ -> store(A()), 1:rand(r, 1:2))
        if rand(r) < .6          # a loop that hands addresses on, also crosswise
            x, y, m = A(), A(), "$part"; from = new(); push!(code, "br label %from$m", "from$m:", "br label %loop$m", "loop$m:")
            p, q, i, p2, q2, i2 = ("%$z$m" for z in ("wp", "wq", "wi", "wpn", "wqn", "win")); cross = rand(r) < .5
            push!(code, "$p = phi i64 [ $x, %from$m ], [ $(cross ? q : p2), %loop$m ]", "$q = phi i64 [ $y, %from$m ], [ $(cross ? p : q2), %loop$m ]", "$i = phi i64 [ 0, %from$m ], [ $i2, %loop$m ]", "$p2 = add i64 $p, 4", "$q2 = add i64 $q, 8", "$i2 = add i64 $i, 1")
            store(rand(r, (p, q, p2))); push!(code, "%again$m = icmp slt i64 $i2, %n", "br i1 %again$m, label %loop$m, label %done$m", "done$m:"); push!(adr, rand(r, (p, q, q2)))
        end
        if rand(r) < .4
            x, y, m = A(), A(), "$part"; push!(code, "br label %h$m", "h$m:", "br i1 %q2, label %l$m, label %j$m", "l$m:", "%lv$m = add i64 $x, 4", "br label %j$m", "j$m:"); push!(adr, put("phi i64 [ %lv$m, %l$m ], [ $y, %h$m ]"))
        end
    end
    foreach(_ -> store(A()), 1:3)
    return """
    define void @entry(i8* %args, i8 %q_) {
    entry:
    %stack = alloca [2 x i64], align 8
    %cell = alloca i64, align 8
    %q = icmp eq i8 %q_, 1
    %np = getelementptr i8, i8* %args, i64 24
    %nq = bitcast i8* %np to i64*
    %n = load i64, i64* %nq, align 8
    %q2 = icmp sgt i64 %n, 3
    %tp = getelementptr i8, i8* %args, i64 32
    %tq = bitcast i8* %tp to i64**
    %table = load i64*, i64** %tq, align 8
    %sp = getelementptr i8, i8* %args, i64 40
    %sq = bitcast i8* %sp to i64**
    %numbers = load i64*, i64** %sq, align 8
    $(join(code, '\n'))
    ret void
    }
    define internal i8* @move(i8* %p, i64 %i) noinline {
    %o = shl i64 %i, 2
    %e = getelementptr i8, i8* %p, i64 %o
    ret i8* %e
    }
    define internal i64 @pick(i64 %x, i64 %y, i1 %q, i8* %all, i32 %id) noinline {
    %c = bitcast i8* %all to i64*
    %l = load i64, i64* %c, align 8
    %s = select i1 %q, i64 %x, i64 %y
    %lp = inttoptr i64 %l to i32*
    %lf = getelementptr i32, i32* %lp, i64 1000
    store i32 %id, i32* %lf, align 4
    ret i64 %s
    }
    declare i64 @llvm.umax.i64(i64, i64)
    """
end
# (LLVM's own compiler for this processor. The context stays, as the code belongs to it)
LLVM.InitializeNativeTarget(); LLVM.InitializeNativeAsmPrinter()
const ALIVE = Any[]
function native(ir)
    context = Context(); mod = parse(LLVM.Module, ir); engine = LLVM.JIT(mod); push!(ALIVE, (context, engine)); address = LLVM.API.LLVMGetFunctionAddress(engine, "entry"); address == 0 && error("no code")
    LLVM.deactivate(context); return engine, address
end
constant_id(store) = (v = store.operands[1]; v isa ConstantInt ? convert(Int, v) : nothing)
function claims(ir)       # number stored => the answer for its address. The store in @pick has the numbers of all its calls
    Context() do _
        mod = parse(LLVM.Module, ir); verify(mod); f = mod.functions["entry"]
        pointers = G.ArgumentPointers(mod.datalayout, G.Parameters(first(f.parameters) => (1, [0, 8, 16, 32, 40], true), collect(f.parameters)[2] => (2, Int[], false)), f); found = Dict{Int,Any}(); all_picks = nothing
        for g in pointers.functions, bb in g.blocks, inst in bb.instructions
            inst isa LLVM.StoreInst || continue; id = constant_id(inst); (address, _, _) = only(G.memory_accesses(inst)); set = G.pointers_of(pointers, address); set = set === nothing ? :unknown : isempty(set) ? :none : sort!([at for (_, at) in set])
            id === nothing ? inst.operands[1].value_type == LLVM.Int32Type() && (all_picks = set) : (found[id] = set)
        end
        return found, all_picks
    end
end
function main(programs, first_seed)
    known = unknown = none = wrong = shown = 0
    for seed in first_seed:first_seed+programs-1
        r = MersenneTwister(seed); from = IDS[] + 1; ir = program(r); found, picks = claims(ir); engine, address = native(ir); hit = Set{Tuple{Int,Int}}()
        for t in 1:4
            memory = [zeros(Int32, BYTES ÷ 4) for _ in 1:4]; at(k) = UInt64(pointer(memory[k])) + 2048; table = [at(4), at(1), at(4), at(3)]; numbers = Int64[1, 0, 3, 2]
            GC.@preserve memory table numbers begin
                args = UInt64[at(1), at(2), at(3), rand(r, 1:6), UInt64(pointer(table)), UInt64(pointer(numbers)), at(4), 0]; ccall(Ptr{Cvoid}(address), Cvoid, (Ptr{UInt8}, UInt8), pointer(args), t % 2)
            end
            for k in 1:4, id in memory[k]; id == 0 || push!(hit, (Int(id), k)); end
        end
        for (id, k) in hit
            set = get(found, id, picks); set === :unknown && (unknown += 1; continue); set === :none && (none += 1; continue); known += 1
            if k == 4 || !(8(k - 1) in set); wrong += 1; shown < 3 && (shown += 1; println("WRONG, seed $seed: store $id went to %", "abcd"[k], ", the tracing says ", set)); end
        end
    end
    return (; known, unknown, wrong)
end

@testset "random programs, numbers $(numbers ? "may be" : "are no") addresses" for numbers in (false, true)
    NUMBERS[] = numbers
    (; known, unknown, wrong) = main(300, 1)
    @test wrong == 0
    @test known > 300       # (it is easy never to be wrong with "unknown")
end

end
