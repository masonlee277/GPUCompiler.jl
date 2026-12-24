# More random programs for the tracing of `ArgumentPointers`, of other shapes than in argument_pointers_random.jl: structs in
# structs, pointers that change places in loops, tables of tables, numbers with a fraction, vectors. `AS` is how arrays come
# out of the arguments: as pointers, as numbers, or mixed. With `OUTSIDE`, addresses that no argument leads to are among them:
# a constant in the code, and a whole number in the arguments.
module OtherRandomPrograms
using GPUCompiler, LLVM, LLVM.IR, Random, Test
const G = GPUCompiler; const AS = Ref("mixed"); const OUTSIDE = Ref(false)
LLVM.InitializeNativeTarget(); LLVM.InitializeNativeAsmPrinter()
const SIZE = 8192; const ROOM = zeros(UInt8, 9SIZE); const BASE = (UInt64(pointer(ROOM)) + SIZE - 1) & ~UInt64(SIZE - 1); BASE >> 32 == (BASE + 7SIZE) >> 32 || error("the block lies across 4 GB, start again")
at(k) = BASE + UInt64((k - 1) * SIZE + 2048)                       # arrays 1 to 5 are arguments, 6 is not
const SLOTS = [0, 16, 24, 40, 56]; const POINTERS = [0, 16, 24, 40, 56, 72, 80, 104]   # 8: two small Int32, 32, 48, 64: small Int64, 72: a table of addresses, 80: small numbers, 88: the address of array 6 as a number, 104: a table of tables
const FUNCTIONS = """
define internal { i8*, i8* } @swap(i8* %p, i8* %q) noinline {
%s = insertvalue { i8*, i8* } undef, i8* %q, 0
%t = insertvalue { i8*, i8* } %s, i8* %p, 1
%i = bitcast i8* %p to i32*
%j = getelementptr i32, i32* %i, i64 900
store i32 9001, i32* %j, align 4
ret { i8*, i8* } %t
}
define internal void @out(i8** %where, i8* %p, i64 %n) noinline {
%o = shl i64 %n, 2
%e = getelementptr i8, i8* %p, i64 %o
store i8* %e, i8** %where, align 8
ret void
}
define internal i8* @element(i8* %all, i64 %n) noinline {
%i = urem i64 %n, 3
%s = bitcast i8* %all to { i8*, i64 }*
%e = getelementptr { i8*, i64 }, { i8*, i64 }* %s, i64 %i, i32 0
%p = load i8*, i8** %e, align 8
%w = bitcast i8* %p to i32*
%j = getelementptr i32, i32* %w, i64 901
store i32 9002, i32* %j, align 4
ret i8* %p
}
define internal i8* @chosen(i1 %c, i8* %p, i8* %q) noinline {
br i1 %c, label %l, label %r
l:
ret i8* %p
r:
%w = bitcast i8* %q to i32*
%j = getelementptr i32, i32* %w, i64 902
store i32 9003, i32* %j, align 4
ret i8* %q
}
define internal void @touch(i8* %p, i64 %n) noinline {
%o = shl i64 %n, 2
%e = getelementptr i8, i8* %p, i64 %o
%w = bitcast i8* %e to i32*
%j = getelementptr i32, i32* %w, i64 903
store i32 9004, i32* %j, align 4
ret void
}
define internal i64 @number(i64 %x, i64 %y, i1 %c) noinline {
%s = select i1 %c, i64 %x, i64 %y
ret i64 %s
}
define internal i8* @walk(i8* %p, i8* %q, i64 %n) noinline {
%z = icmp eq i64 %n, 0
br i1 %z, label %end, label %more
end:
%w = bitcast i8* %p to i32*
%j = getelementptr i32, i32* %w, i64 904
store i32 9005, i32* %j, align 4
ret i8* %p
more:
%m = sub i64 %n, 1
%r = call i8* @walk(i8* %q, i8* %p, i64 %m)
ret i8* %r
}
define internal i8* @fetch(i8** %place) noinline {
%p = load i8*, i8** %place, align 8
%w = bitcast i8* %p to i32*
%j = getelementptr i32, i32* %w, i64 905
store i32 9006, i32* %j, align 4
ret i8* %p
}
define internal i8* @same(i8* %p, i8* %q) noinline {
ret i8* %p
}
define internal i8* @other(i8* %p, i8* %q) noinline {
ret i8* %q
}
@cell_of_all = internal global i64 0, align 8
@fixed = internal constant [2 x i64] [i64 $(at(6) % Int64), i64 $(at(4) % Int64)], align 8
declare i8* @llvm.ptrmask.p0i8.i64(i8*, i64)
declare i64 @llvm.umax.i64(i64, i64)
declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.bswap.i64(i64)
declare i64 @llvm.fshl.i64(i64, i64, i64)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias, i8* noalias, i64, i1)
"""
function program(r)
    code = String[]; allocas = String[]; n = Ref(0); id = Ref(0); shape_of = Dict{Int,Set{Int}}(9001 => Set([1]), 9002 => Set([4]), 9003 => Set([5]), 9004 => Set([42]), 9005 => Set([44]), 9006 => Set([60]))
    new() = "%v$(n[] += 1)"; put(rest...) = (v = new(); push!(code, "$v = " * string(rest...)); v); slot(T) = (v = new(); push!(allocas, "$v = alloca $T, align 16"); v)
    adr = Tuple{String,Set{Int}}[]; small = ["%n", "%m"]; used = Ref(Set{Int}()); label = Ref(0); lab() = "x$(label[] += 1)"
    take() = ((v, s) = rand(r) < .6 ? adr[max(1, end - rand(r, 0:4))] : rand(r, adr); union!(used[], s); v)          # all addresses are i8* here
    N() = rand(r, small); num(p) = put("ptrtoint i8* $p to i64"); ptr(x) = put("inttoptr i64 $x to i8*"); cond() = rand(r, ("%q", "%q2")); args(o) = put("getelementptr i8, i8* %args, i64 $o")
    function argument(o)
        way = AS[] == "mixed" ? rand(r, 1:3) : AS[] == "pointers" ? 1 : 2; p = args(o)
        way == 1 && return put("load i8*, i8** $(put("bitcast i8* $p to i8**")), align 8"); way == 2 && return ptr(put("load i64, i64* $(put("bitcast i8* $p to i64*")), align 8"))
        return ptr(put("bitcast double $(put("load double, double* $(put("bitcast i8* $p to double*")), align 8")) to i64"))
    end
    store(p) = (id[] += 1; shape_of[id[]] = copy(used[]); push!(code, "store i32 $(id[]), i32* $(put("bitcast i8* $p to i32*")), align 4"))
    vec(T, x, y) = put("insertelement <2 x $T> $(put("insertelement <2 x $T> undef, $T $x, i32 0")), $T $y, i32 1")
    function shape(k)
        used[] = Set([k]); PP = "{ { i8*, i32 }, { i64, i8* } }"
        k == 1 && (s = put("call { i8*, i8* } @swap(i8* $(take()), i8* $(take()))"); return put("extractvalue { i8*, i8* } $s, $(rand(r, 0:1))"))
        k == 2 && (s = put("insertvalue $PP undef, i8* $(take()), 0, 0"); s = put("insertvalue $PP $s, i8* $(take()), 1, 1"); a = put("extractvalue $PP $s, 0, 0"); b = put("extractvalue $PP $s, 1, 1"); s = put("insertvalue $PP $s, i8* $b, 0, 0"); s = put("insertvalue $PP $s, i8* $a, 1, 1"); f = put("extractvalue $PP $s, $(rand(r, 0:1))" ); return rand(r) < .5 ? put("extractvalue $PP $s, 0, 0") : put("extractvalue $PP $s, 1, 1"))
        k == 3 && (i = put("urem i64 $(N()), 3"); e = put("getelementptr { i8*, i64 }, { i8*, i64 }* $(put("bitcast i8* $(args(24)) to { i8*, i64 }*")), i64 $i"); rand(r) < .5 && return put("extractvalue { i8*, i64 } $(put("load { i8*, i64 }, { i8*, i64 }* $e, align 8")), 0"); return put("load i8*, i8** $(put("getelementptr { i8*, i64 }, { i8*, i64 }* $e, i64 0, i32 0")), align 8"))
        k == 4 && return put("call i8* @element(i8* $(args(24)), i64 $(N()))")
        k == 5 && return put("call i8* @chosen(i1 $(cond()), i8* $(take()), i8* $(take()))")
        k == 6 && (w = slot("i8*"); push!(code, "call void @out(i8** $w, i8* $(take()), i64 $(N()))"); return put("load i8*, i8** $w, align 8"))
        if k == 7      # a pair of addresses goes round a loop as one value, and changes places
            x, y, h, l, d, T = take(), take(), lab(), lab(), lab(), "{ i8*, i8* }"; s = put("insertvalue $T $(put("insertvalue $T undef, i8* $x, 0")), i8* $y, 1"); p, q, i, j = new(), new(), new(), new()
            a, b, c, z = new(), new(), new(), new(); push!(code, "br label %$h", "$h:", "br label %$l", "$l:", "$p = phi $T [ $s, %$h ], [ $q, %$l ]", "$i = phi i64 [ 0, %$h ], [ $j, %$l ]", "$a = extractvalue $T $p, 0", "$b = extractvalue $T $p, 1", "$c = insertvalue $T $p, i8* $b, 0", "$q = insertvalue $T $c, i8* $a, 1", "$j = add i64 $i, 1", "$z = icmp slt i64 $j, %n", "br i1 $z, label %$l, label %$d", "$d:")
            return put("extractvalue $T $(rand(r, (p, q))), $(rand(r, 0:1))")
        end
        if k == 8; x, y = (put("bitcast i64 $(num(take())) to double") for _ in 1:2); d = put("select i1 $(cond()), double $x, double $y"); w = slot("double"); push!(code, "store double $d, double* $w, align 8"); return rand(r) < .5 ? put("load i8*, i8** $(put("bitcast double* $w to i8**")), align 8") : ptr(put("bitcast double $(put("load double, double* $w, align 8")) to i64")); end
        k == 9 && (v = vec("i8*", take(), take()); w = put("shufflevector <2 x i8*> $v, <2 x i8*> undef, <2 x i32> <i32 1, i32 0>"); return put("extractelement <2 x i8*> $w, i64 $(rand(r) < .5 ? rand(r, 0:1) : put("and i64 $(N()), 1"))"))
        if k == 10; v, w = vec("i64", num(take()), num(take())), vec("i64", num(take()), num(take())); w = put("shufflevector <2 x i64> $v, <2 x i64> $w, <2 x i32> <i32 $(rand(r, 0:3)), i32 $(rand(r, 0:3))>"); w = put("bitcast <2 x double> $(put("bitcast <2 x i64> $w to <2 x double>")) to <2 x i64>"); return ptr(put("extractelement <2 x i64> $w, i32 $(rand(r, 0:1))")); end
        if k == 11      # two loops, one in the other, and three variables that hand their address on
            x, y, z = take(), take(), take(); h, l, m, e, d = lab(), lab(), lab(), lab(), lab(); p, q, s, i, i2, a, a2, j, j2, c1, c2 = (new() for _ in 1:11)
            push!(code, "br label %$h", "$h:", "br label %$l", "$l:", "$p = phi i8* [ $x, %$h ], [ $q, %$e ]", "$q = phi i8* [ $y, %$h ], [ $s, %$e ]", "$s = phi i8* [ $z, %$h ], [ $a, %$e ]", "$i = phi i64 [ 0, %$h ], [ $i2, %$e ]", "br label %$m", "$m:", "$a = phi i8* [ $p, %$l ], [ $a2, %$m ]", "$j = phi i64 [ 0, %$l ], [ $j2, %$m ]")
            push!(code, "$a2 = getelementptr i8, i8* $a, i64 4"); store(rand(r, (a, a2, s))); push!(code, "$j2 = add i64 $j, 1", "$c1 = icmp slt i64 $j2, 3", "br i1 $c1, label %$m, label %$e", "$e:", "$i2 = add i64 $i, 1", "$c2 = icmp slt i64 $i2, %n", "br i1 $c2, label %$l, label %$d", "$d:")
            return rand(r, (p, q, s, a))
        end
        if k in (12, 13)      # tables of addresses, and a table of tables
            t = k == 12 ? argument(72) : put("load i8*, i8** $(put("getelementptr i8*, i8** $(put("bitcast i8* $(argument(104)) to i8**")), i64 $(put("and i64 $(N()), 1"))")), align 8"); e = put("getelementptr i8*, i8** $(put("bitcast i8* $t to i8**")), i64 $(put("and i64 $(N()), 7"))")
            return rand(r) < .5 ? put("load i8*, i8** $e, align 8") : ptr(put("load i64, i64* $(put("bitcast i8** $e to i64*")), align 8"))
        end
        if k == 14; x, y = num(take()), num(take()); hi = put("zext i32 $(put("trunc i64 $(put("lshr i64 $x, 32")) to i32")) to i64"); lo = put("zext i32 $(put("trunc i64 $y to i32")) to i64"); return ptr(put("$(rand(r, ("or", "add"))) i64 $(put("shl i64 $hi, 32")), $lo")); end
        k == 15 && return ptr(put("or i64 $(put("and i64 $(num(take())), $(-SIZE)")), $(put("and i64 $(num(take())), $(SIZE - 1)"))"))
        k == 16 && (c = cond(); x = put("select i1 $c, i8* $(take()), i8* null"); return put("select i1 $c, i8* $x, i8* $(take())"))
        if k == 17      # undefined on the way that isn't taken
            c, x, y, h, l, j = cond(), take(), take(), lab(), lab(), lab(); push!(code, "br label %$h", "$h:", "br i1 $c, label %$l, label %$j", "$l:", "br label %$j", "$j:"); p = put("phi i8* [ $x, %$l ], [ undef, %$h ]"); return put("select i1 $c, i8* $p, i8* $y")
        end
        if k == 18; x, y = num(take()), num(take()); a = put("xor i64 $x, $y"); b = put("xor i64 $a, $y"); c = put("xor i64 $a, $b"); return ptr(rand(r, (b, c))); end
        if k == 19; x, y = num(take()), num(take()); e = put("sub i64 $y, $x"); return ptr(put("sub i64 $y, $e")); end
        k == 20 && return ptr(put("sub i64 0, $(put("sub i64 0, $(num(take()))"))"))
        k == 21 && return ptr(put("call i64 @llvm.$(rand(r, ("umax", "umin"))).i64(i64 $(num(take())), i64 $(num(take())))"))
        k == 22 && (w = slot("{ i8*, [2 x i32], i8* }"); b = put("bitcast { i8*, [2 x i32], i8* }* $w to i8*"); push!(code, "call void @llvm.memcpy.p0i8.p0i8.i64(i8* $b, i8* %args, i64 24, i1 false)"); f = put("getelementptr { i8*, [2 x i32], i8* }, { i8*, [2 x i32], i8* }* $w, i64 0, i32 $(rand(r, (0, 2)))"); rand(r) < .5 && push!(code, "store i8* $(take()), i8** $f, align 8"); return put("load i8*, i8** $f, align 8"))
        if k == 23; w = slot("[2 x i32]"); x = num(take()); a, b = (put("getelementptr [2 x i32], [2 x i32]* $w, i64 0, i64 $o") for o in 0:1); push!(code, "store i32 $(put("trunc i64 $x to i32")), i32* $a, align 8", "store i32 $(put("trunc i64 $(put("lshr i64 $x, 32")) to i32")), i32* $b, align 4"); return put("load i8*, i8** $(put("bitcast [2 x i32]* $w to i8**")), align 8"); end
        if k == 24; o = rand(r, SLOTS); lo, hi = (put("load i32, i32* $(put("bitcast i8* $(args(o + d)) to i32*")), align 4") for d in (0, 4)); v = vec("i32", lo, hi); return ptr(put("bitcast <2 x i32> $v to i64")); end
        k == 25 && (w = slot("i64"); push!(code, "store i64 $(num(take())), i64* $w, align 8"); x = put("load i64, i64* $w, align 8"); c = put("cmpxchg i64* $w, i64 $x, i64 $(num(take())) monotonic monotonic"); return rand(r) < .5 ? ptr(put("extractvalue { i64, i1 } $c, 0")) : ptr(put("load i64, i64* $w, align 8")))
        if k == 26; x, y = (put("zext i64 $(num(take())) to i128") for _ in 1:2); b = put("or i128 $(put("shl i128 $x, 64")), $y"); return ptr(put("trunc i128 $(rand(r) < .5 ? b : put("lshr i128 $b, 64")) to i64")); end
        k == 27 && (x = num(take()); return ptr(rand(r) < .5 ? put("call i64 @llvm.bswap.i64(i64 $(put("call i64 @llvm.bswap.i64(i64 $x)")))") : (y = put("call i64 @llvm.fshl.i64(i64 $x, i64 $x, i64 32)"); put("call i64 @llvm.fshl.i64(i64 $y, i64 $y, i64 32)"))))
        k == 28 && return put("getelementptr i8, i8* $(take()), i64 $(put("shl i64 $(N()), 2"))")
        k == 29 && (i = put("and i64 $(N()), 3"); push!(small, put("load i64, i64* $(put("getelementptr i64, i64* $(put("bitcast i8* $(argument(80)) to i64*")), i64 $i")), align 8")); return take())
        k == 30 && return argument(rand(r, SLOTS))
        if k == 31      # two pairs of an array of structs on the stack, one field of each written by a running index
            w = slot("[2 x { i64, i8* }]"); for o in 0:1; push!(code, "store i8* $(take()), i8** $(put("getelementptr [2 x { i64, i8* }], [2 x { i64, i8* }]* $w, i64 0, i64 $o, i32 1")), align 8"); end
            e = put("getelementptr [2 x { i64, i8* }], [2 x { i64, i8* }]* $w, i64 0, i64 $(put("and i64 $(N()), 1"))"); return put("extractvalue { i64, i8* } $(put("load { i64, i8* }, { i64, i8* }* $e, align 8")), 1")
        end
        k == 32 && return put("select i1 $(cond()), i8* $(take()), i8* inttoptr (i64 $(at(6) % Int64) to i8*)")
        k == 33 && return put("select i1 $(cond()), i8* $(take()), i8* $(ptr(put("load i64, i64* $(put("bitcast i8* $(args(88)) to i64*")), align 8")))")
        k == 34 && (x = put("load i64, i64* $(put("bitcast i8* $(args(88)) to i64*")), align 8"); return ptr(put("select i1 $(cond()), i64 $(num(take())), i64 $x")))
        k == 35 && return ptr(put("select i1 $(cond()), i64 $(num(take())), i64 $(at(6) % Int64)"))
        if k == 36      # a number that is an address travels in a struct beside a pointer
            T = "{ i8*, i64 }"; s = put("load $T, $T* $(put("bitcast i8* $(args(80)) to $T*")), align 8"); t = put("insertvalue $T $(put("insertvalue $T undef, i8* $(take()), 0")), i64 $(num(take())), 1"); return ptr(put("extractvalue $T $(put("select i1 $(cond()), $T $s, $T $t")), 1"))
        end
        if k == 37      # the same, put in by hand
            T = "{ i8*, i64 }"; u = put("load i64, i64* $(put("bitcast i8* $(args(88)) to i64*")), align 8"); t = put("insertvalue $T $(put("insertvalue $T undef, i8* $(take()), 0")), i64 $u, 1"); o = rand(r, 0:1); x = put("extractvalue $T $t, $o"); return o == 0 ? x : ptr(x)
        end
        k == 41 && (e = put("getelementptr [2 x i64], [2 x i64]* @fixed, i64 0, i64 $(put("and i64 $(N()), 1"))"); return ptr(put("load i64, i64* $e, align 8")))
        k == 42 && (push!(code, "call void @touch(i8* $(take()), i64 $(N()))", "call void @touch(i8* $(rand(r) < .5 ? take() : ptr(num(take()))), i64 $(N()))"); return take())
        if k == 43; x, y = num(take()), num(take()); return ptr(put("call i64 @number(i64 $x, i64 $y, i1 $(cond()))")); end
        if k == 44; x, y = take(), take(); return put("call i8* @walk(i8* $x, i8* $y, i64 $(rand(r, 1:4)))"); end
        if k == 45; push!(code, "store i64 $(num(take())), i64* @cell_of_all, align 8"); return ptr(put("load i64, i64* @cell_of_all, align 8")); end
        if k == 46      # 48 bits hold an address as well
            x = put("trunc i64 $(num(take())) to i48"); t = put("getelementptr i8*, i8** $(put("bitcast i8* $(argument(72)) to i8**")), i64 $(put("and i64 $(N()), 7"))"); y = rand(r) < .5 ? put("load i48, i48* $(put("bitcast i8** $t to i48*")), align 8") : put("trunc i64 $(num(take())) to i48"); return ptr(put("zext i48 $(put("select i1 $(cond()), i48 $x, i48 $y")) to i64"))
        end
        if k == 47; w = slot("i64"); x, y = num(take()), num(take()); push!(code, "store i64 $x, i64* $w, align 8"); d = put("sub i64 $y, $x"); put("atomicrmw add i64* $w, i64 $d monotonic"); return ptr(put("load atomic i64, i64* $w monotonic, align 8")); end
        k == 48 && return ptr(put("load volatile i64, i64* $(put("bitcast i8* $(args(rand(r, SLOTS))) to i64*")), align 8"))
        k == 49 && return put("call i8* @llvm.ptrmask.p0i8.i64(i8* $(take()), i64 -4)")
        k == 50 && return put("addrspacecast i8 addrspace(1)* $(put("addrspacecast i8* $(take()) to i8 addrspace(1)*")) to i8*")
        if k == 51; x = put("load i128, i128* $(put("bitcast i8* $(args(16)) to i128*")), align 8"); return ptr(put("trunc i128 $(rand(r) < .5 ? x : put("lshr i128 $x, 64")) to i64")); end
        if k == 52      # which place of the arguments is loaded, is a choice as well
            x, y = args(rand(r, SLOTS)), args(rand(r, SLOTS)); return put("load i8*, i8** $(put("bitcast i8* $(put("select i1 $(cond()), i8* $x, i8* $y")) to i8**")), align 8")
        end
        k == 53 && return put("load i8*, i8** $(put("inttoptr i64 $(put("add i64 $(put("ptrtoint i8* %args to i64")), $(rand(r, SLOTS))")) to i8**")), align 8")
        if k == 54; v = vec("i8*", take(), take()); w = put("getelementptr i8, <2 x i8*> $v, <2 x i64> <i64 4, i64 8>"); return put("extractelement <2 x i8*> $w, i32 $(rand(r, 0:1))"); end
        if k == 55; v, w = vec("i8*", take(), take()), vec("i8*", take(), take()); x = put("select <2 x i1> <i1 true, i1 false>, <2 x i8*> $v, <2 x i8*> $w"); return put("extractelement <2 x i8*> $x, i32 $(rand(r, 0:1))"); end
        if k == 56; x, y = take(), take(); f = put("select i1 $(cond()), i8* (i8*, i8*)* @same, i8* (i8*, i8*)* @other"); return put("call i8* $f(i8* $x, i8* $y)"); end
        if k == 57      # four ways meet
            x, y, z, u = take(), take(), take(), take(); h, a, b, c, j = lab(), lab(), lab(), lab(), lab(); push!(code, "br label %$h", "$h:", "switch i64 $(N()), label %$j [ i64 1, label %$a i64 2, label %$b i64 3, label %$c ]", "$a:", "br label %$j", "$b:", "br label %$j", "$c:", "br label %$j", "$j:"); return put("phi i8* [ $x, %$h ], [ $y, %$a ], [ $z, %$b ], [ $u, %$c ]")
        end
        if k == 58; v = put("insertelement <2 x i64> <i64 $(at(6) % Int64), i64 $(at(6) % Int64)>, i64 $(num(take())), i32 $(rand(r, 0:1))"); return ptr(put("extractelement <2 x i64> $v, i32 $(rand(r, 0:1))")); end
        if k == 59; T = "{ i8*, i64 }"; t = put("insertvalue $T $(put("insertvalue $T undef, i8* $(take()), 0")), i64 $(num(take())), 1"); s = put("select i1 $(cond()), $T $t, $T { i8* inttoptr (i64 $(at(6) % Int64) to i8*), i64 $(at(6) % Int64) }"); return rand(r) < .5 ? put("extractvalue $T $s, 0") : ptr(put("extractvalue $T $s, 1")); end
        if k == 60      # one function loads from the arguments for one caller, and from the stack for another
            w = slot("i8*"); push!(code, "store i8* $(take()), i8** $w, align 8"); x = put("call i8* @fetch(i8** $(put("bitcast i8* $(args(rand(r, SLOTS))) to i8**")))"); y = put("call i8* @fetch(i8** $w)"); return rand(r, (x, y))
        end
        if k == 61      # a loop that begins at a constant address
            h, l, d = lab(), lab(), lab(); p, i, i2, z = new(), new(), new(), new(); x = num(take()); push!(code, "br label %$h", "$h:", "br label %$l", "$l:", "$p = phi i64 [ $(at(6) % Int64), %$h ], [ $x, %$l$l ]", "$i = phi i64 [ 0, %$h ], [ $i2, %$l$l ]", "$i2 = add i64 $i, 1", "$z = icmp slt i64 $i2, 2", "br i1 $(cond()), label %$d, label %$l$l", "$l$l:", "br i1 $z, label %$l, label %$d", "$d:"); return ptr(p)
        end
        if k == 62; push!(code, "call void @touch(i8* inttoptr (i64 $(at(6) % Int64) to i8*), i64 $(N()))"); return ptr(put("call i64 @number(i64 $(num(take())), i64 $(at(6) % Int64), i1 $(cond()))")); end
        if k == 38      # structs that are built from zeros, as in the flux kernels
            T = "{ { float, [1 x i8*] }, [2 x float] }"; made() = (s = put("insertvalue $T zeroinitializer, float 1.0, 0, 0"); s = put("insertvalue $T $s, i8* $(take()), 0, 1, 0"); put("insertvalue $T $s, float 2.0, 1, 0")); x = made(); y = made(); return put("extractvalue $T $(put("select i1 $(cond()), $T $x, $T $y")), 0, 1, 0")
        end
    end
    foreach(o -> push!(adr, (argument(o), Set{Int}())), shuffle(r, SLOTS)[1:3])
    for part in 1:rand(r, 1:3); for _ in 1:rand(r, 2:7); k = rand(r) < .6 ? rand(r, OUTSIDE[] ? (41:62) : [42:57; 60]) : rand(r, OUTSIDE[] ? (1:38) : [1:31; 38]); v = shape(k); push!(adr, (v, copy(used[]))); end; for _ in 1:rand(r, 1:3); used[] = Set{Int}(); store(take()); end; end
    return """
    define void @entry(i8* %args, i8 %q_) {
    entry:
    $(join(allocas, '\n'))
    %q = icmp eq i8 %q_, 1
    %np = getelementptr i8, i8* %args, i64 8
    %nq = bitcast i8* %np to i32*
    %n4 = load i32, i32* %nq, align 4
    %n = sext i32 %n4 to i64
    %mp = getelementptr i8, i8* %args, i64 32
    %mq = bitcast i8* %mp to i64*
    %m = load i64, i64* %mq, align 8
    %q2 = icmp sgt i64 %n, 3
    $(join(code, '\n'))
    ret void
    }
    $FUNCTIONS""", shape_of
end
constant_id(store) = (v = store.operands[1]; v isa ConstantInt && v.value_type == LLVM.Int32Type() ? convert(Int, v) : nothing)
function claims(ir)
    Context() do _
        mod = parse(LLVM.Module, ir); verify(mod); f = mod.functions["entry"]; found = Dict{Int,Any}()
        note(id, set) = (found[id] = set)
        pointers = G.ArgumentPointers(mod.datalayout, G.Parameters(first(f.parameters) => (1, POINTERS, true), collect(f.parameters)[2] => (2, Int[], false)), f)
        for g in pointers.functions, bb in g.blocks, inst in bb.instructions
            inst isa LLVM.StoreInst || continue; id = constant_id(inst); id === nothing && continue; set = G.pointers_of(pointers, inst.operands[2]); note(id, set === nothing ? :unknown : isempty(set) ? :none : sort!([o for (_, o) in set]))
        end
        return found
    end
end
const ALIVE = Any[]
function native(ir)
    context = Context(); mod = parse(LLVM.Module, ir); engine = LLVM.JIT(mod); push!(ALIVE, (context, engine)); address = LLVM.API.LLVMGetFunctionAddress(engine, "entry"); address == 0 && error("no code"); LLVM.deactivate(context); return Ptr{Cvoid}(address)
end
function main(programs, first_seed)
    known = unknown = none = wrong = shown = failed = 0
    table = UInt64[at(6), at(1), at(3), at(4), at(6), at(2), at(5), at(6)]; numbers = Int64[1, 0, 3, 2]; tables = UInt64[pointer(table), pointer(table)]
    for seed in first_seed:first_seed+programs-1
        r = MersenneTwister(seed); ir, shape_of = program(r); found = try claims(ir) catch err; failed += 1; failed <= 2 && println("THE TRACING FAILS, seed $seed: ", first(sprint(showerror, err), 300)); continue; end; f = native(ir); hit = Set{Tuple{Int,Int}}()
        for t in 1:4
            fill!(ROOM, 0); args = UInt64[at(1), UInt64(rand(r, 1:6)) | UInt64(rand(r, 1:6)) << 32, at(2), at(3), rand(r, 1:6), at(4), rand(r, 1:6), at(5), rand(r, 1:6), pointer(table), pointer(numbers), at(6), 0, pointer(tables), 0]
            GC.@preserve args table numbers tables ccall(f, Cvoid, (Ptr{UInt8}, UInt8), pointer(args), t % 2)
            for k in 1:6, c in 0:SIZE÷4-1; id = unsafe_load(Ptr{Int32}(BASE + (k - 1) * SIZE), c + 1); id == 0 || push!(hit, (Int(id), k)); end
        end
        for (id, k) in hit
            set = found[id]; set === :unknown && (unknown += 1; continue); set === :none && (none += 1; continue); known += 1; k <= 5 && SLOTS[k] in set && continue
            wrong += 1
        end
    end
    return (; known, unknown, wrong, failed)
end

@testset "other random programs, arrays as $as$(outside ? ", and addresses from outside" : "")" for (as, outside, seed) in
        (("mixed", false, 1), ("pointers", false, 1), ("numbers", false, 1), ("mixed", true, 1), ("pointers", true, 9_000_001))
    AS[], OUTSIDE[] = as, outside
    (; known, wrong, failed) = main(200, seed)
    @test wrong == failed == 0
    @test known > 100
end

end
