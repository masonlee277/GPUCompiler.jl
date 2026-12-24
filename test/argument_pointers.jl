using GPUCompiler, Test
using GPUCompiler: ArgumentPointers, memory_accesses, pointer_offsets, pointer_origin, pointers_of
using LLVM, LLVM.IR

# Trace the functions in `ir`. The first one is a kernel with a parameter `%args` that holds pointers at bytes 0, 8 and
# 16, and a number at byte 24. It is passed by reference. Returns the pointers of each named instruction, and a
# function for all memory that is read or written.
function traced(test, body; others="")
    @dispose ctx=Context(; opaque_pointers=true) begin
        ir = """
            define void @kernel(ptr %args) {
            entry:
                %a = load ptr, ptr %args
                %args_b = getelementptr i8, ptr %args, i64 8
                %b = load i64, ptr %args_b
                %args_n = getelementptr i8, ptr %args, i64 24
                %n = load i64, ptr %args_n
                %a_int = ptrtoint ptr %a to i64
            $body
                ret void
            }
            declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() #0
            declare void @llvm.nvvm.barrier0() #1
            declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
            declare void @unknown(ptr)
            $others
            attributes #0 = { memory(none) }
            attributes #1 = { convergent }
            """
        @dispose mod=parse(LLVM.Module, ir) begin
            kernel = mod.functions["kernel"]
            parameters = GPUCompiler.Parameters(only(kernel.parameters) => (1, [0, 8, 16], true))
            pointers = ArgumentPointers(mod.datalayout, parameters, kernel)
            named = Dict(inst.name => inst for f in pointers.functions for bb in f.blocks for inst in bb.instructions if !isempty(inst.name))
            of(name) = (found = pointers_of(pointers, named[name]); found === nothing ? :unknown : sort!([offset for (_, offset) in found]))
            touched() = [memory_accesses(inst) isa String ? memory_accesses(inst) :
                         [(something(pointers_of(pointers, address), :unknown), reads, writes) for (address, reads, writes) in memory_accesses(inst)]
                         for f in pointers.functions for bb in f.blocks for inst in bb.instructions if isempty(inst.name) && !(inst isa Union{LLVM.RetInst,LLVM.BrInst})]
            test(of, touched, pointers, named)
        end
    end
end

const A, B, C = 0, 8, 16
from(offsets...) = Set((1, offset) for offset in offsets)

@testset "where pointers are in a type" begin
    @test pointer_offsets(Ptr{Int}) == [0]
    @test pointer_offsets(Tuple{Int,Core.LLVMPtr{Float32,1},Float64,Tuple{Int32,Ptr{Cvoid}}}) == [8, 32]
    @test pointer_offsets(Tuple{Int,UInt,Float64}) == []
    @test pointer_offsets(Vector{Int}) === nothing
end

@testset "addresses" begin
    traced("""
            %i = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
            %index = zext i32 %i to i64
            %element = getelementptr float, ptr %a, i64 %index
            %sum = add i64 %b, %index
            %bytes = mul i64 %n, 4
            %far = add i64 %sum, %bytes
            %aligned = and i64 %far, -128
            %b_element = inttoptr i64 %aligned to ptr
            """) do of, _, pointers, named
        @test of("i") == of("index") == of("n") == of("bytes") == []
        @test of("a") == of("a_int") == of("element") == [A]
        @test of("b") == of("sum") == of("far") == of("aligned") == of("b_element") == [B]
        @test pointer_origin(pointers, named["b_element"]) == (1, B)
        @test pointer_origin(pointers, named["n"]) === nothing
    end
end

@testset "the distance between two arrays" begin
    traced("""
            %distance = sub i64 %b, %a_int
            %there = add i64 %a_int, %distance
            %pointer = getelementptr i8, ptr %a, i64 %distance
            %cells = ashr i64 %distance, 2
            %cell = add i64 %cells, %n
            %bytes = shl i64 %cell, 2
            %by_cells = add i64 %a_int, %bytes
            %twice = add i64 %a_int, %b
            """) do of, _, pointers, named
        for name in ("distance", "there", "pointer", "cells", "bytes", "by_cells", "twice")
            @test of(name) == :unknown
            @test pointer_origin(pointers, named[name]) === nothing
        end
    end
end

@testset "several arrays" begin
    traced("""
            %odd = trunc i64 %n to i1
            %b_pointer = inttoptr i64 %b to ptr
            %one_of_two = select i1 %odd, ptr %a, ptr %b_pointer
            br label %loop
        loop:
            %p = phi ptr [ %a, %entry ], [ %q, %loop ]
            %q = phi ptr [ %b_pointer, %entry ], [ %p, %loop ]
            %k = phi i64 [ 0, %entry ], [ %next, %loop ]
            %next = add i64 %k, 1
            %q_element = getelementptr float, ptr %q, i64 %k
            %again = icmp slt i64 %next, %n
            br i1 %again, label %loop, label %done
        done:
            %any_place = getelementptr ptr, ptr %args, i64 %n
            %any = load ptr, ptr %any_place
            %two = load <2 x i64>, ptr %args_b
            %second = extractelement <2 x i64> %two, i32 1
            %half = load i32, ptr %args_b
            %place_c = getelementptr i8, ptr %args, i64 16
            %both = load { ptr, i64 }, ptr %place_c
            %c = extractvalue { ptr, i64 } %both, 0
            %arrays = load { ptr, ptr }, ptr %args_b
            %one = extractvalue { ptr, ptr } %arrays, 1
            %x = sitofp i64 %n to float
            %with_x = insertvalue { float, [1 x ptr] } zeroinitializer, float %x, 0
            %with_a = insertvalue { float, [1 x ptr] } %with_x, ptr %a, 1, 0
            %with_b = insertvalue { float, [1 x ptr] } %with_x, ptr %b_pointer, 1, 0
            %filled = select i1 %odd, { float, [1 x ptr] } %with_a, { float, [1 x ptr] } %with_b
            %a_or_b = extractvalue { float, [1 x ptr] } %filled, 1, 0
            """) do of, _, pointers, named
        @test of("one_of_two") == of("p") == of("q") == of("q_element") == [A, B]
        @test of("k") == of("next") == []
        # (there is a number behind the arrays, which may be an address)
        @test of("any") == :unknown
        @test issubset([C], of("second")) && of("two") == [B, C]
        @test of("half") == [B]
        # a struct with a number in it isn't only made of pointers. (Whole structs are rare: LLVM loads their fields)
        @test of("both") == of("c") == :unknown && of("arrays") == of("one") == [B, C]
        @test of("filled") == of("a_or_b") == [A, B]
        @test pointer_origin(pointers, named["q"]) === nothing
    end
end

# A number is an offset in a sum, but it may also be an address itself
@testset "a number among pointers" begin
    traced("""
            %odd = trunc i64 %n to i1
            %n_pointer = inttoptr i64 %n to ptr
            %a_or_number = select i1 %odd, ptr %a, ptr %n_pointer
            %word = load i64, ptr %a
            %low = trunc i64 %word to i32
            %shifted = lshr i64 %word, 32
            %high = trunc i64 %shifted to i32
            %low_part = zext i32 %low to i64
            %high_part = zext i32 %high to i64
            %up = shl i64 %high_part, 32
            %whole = or i64 %up, %low_part
            %a_or_halves = select i1 %odd, i64 %a_int, i64 %whole
            %a_or_constant = select i1 %odd, i64 %a_int, i64 140001234567168
            %a_or_null = select i1 %odd, ptr %a, ptr null
            %a_or_undef = select i1 %odd, i64 %a_int, i64 undef
            %from_a = sub i64 %n, %a_int
            %to_number = add i64 %a_int, %from_a
            %constant_added = add i64 %a_int, 4096
            br label %loop
        loop:
            %p = phi i64 [ %a_int, %entry ], [ %whole, %loop ]
            %k = phi i64 [ 0, %entry ], [ %next, %loop ]
            %moved = add i64 %a_int, %k
            %next = add i64 %k, 4
            br i1 %odd, label %loop, label %done
        done:
            """) do of, _, pointers, named
        @test of("a_or_number") == of("a_or_halves") == of("p") == :unknown
        @test of("k") == of("next") == [] && of("moved") == of("constant_added") == [A]
        # a constant can be an address, too, but nothing isn't one
        @test of("a_or_constant") == of("from_a") == of("to_number") == :unknown
        @test of("a_or_null") == of("a_or_undef") == [A]
    end
end

@testset "addresses from memory" begin
    traced("""
            %odd = trunc i64 %n to i1
            %other = load ptr, ptr %a
            %number = load i64, ptr %a
            %index = load i32, ptr %a
            %wide = sext i32 %index to i64
            %indexed = getelementptr float, ptr %a, i64 %wide
            %by_number = getelementptr float, ptr %a, i64 %number
            %count = atomicrmw add ptr %a, i64 1 monotonic
            %by_count = getelementptr float, ptr %a, i64 %count
            %small = trunc i64 %number to i32
            %scaled = shl i64 %number, 2
            %address_of_48_bits = trunc i64 %number to i48
            %widened = zext i48 %address_of_48_bits to i64
            %a_or_48_bits = select i1 %odd, i64 %a_int, i64 %widened
            %sum = add i64 %a_int, %scaled
            %sum_pointer = inttoptr i64 %sum to ptr
            %from_number = inttoptr i64 %number to ptr
            %base_or_number = select i1 %odd, ptr %a, ptr %other
            %pair = load <2 x float>, ptr %a
            %bits = bitcast <2 x float> %pair to i64
            %copy = alloca [2 x ptr]
            call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %args, i64 16, i1 false)
            %copied = getelementptr ptr, ptr %copy, i64 %n
            %from_stack = load ptr, ptr %copied
            """) do of, _, pointers, named
        @test of("other") == of("number") == of("bits") == of("from_stack") == :unknown
        @test of("index") == of("wide") == of("small") == [] && of("indexed") == [A]
        # as an index a number can't leave the array, but in a sum it may be the way to another one
        @test of("by_number") == of("by_count") == [A]
        @test of("scaled") == of("sum") == of("sum_pointer") == of("from_number") == of("base_or_number") == of("a_or_48_bits") == :unknown
        @test pointers_of(pointers, named["copied"]) == GPUCompiler.OWN_MEMORY
    end
end

@testset "functions with a body" begin
    others = """
        define internal ptr @element(ptr %array, i64 %index, ptr %all) {
            %element = getelementptr float, ptr %array, i64 %index
            %place_c = getelementptr i8, ptr %all, i64 8
            %c = load ptr, ptr %place_c
            store float 0.0, ptr %c
            ret ptr %element
        }"""
    traced("""
            %a_element = call ptr @element(ptr %a, i64 %n, ptr %args_b)
            """; others) do of, touched, pointers, named
        @test length(pointers.functions) == 2
        @test of("a_element") == of("element") == [A]
        @test of("c") == [C]
        @test touched() == [[(from(C), false, true)]]
    end
    # called from two places, with other arrays and another place in the arguments
    traced("""
            %b_pointer = inttoptr i64 %b to ptr
            %a_element = call ptr @element(ptr %a, i64 %n, ptr %args_b)
            %b_element = call ptr @element(ptr %b_pointer, i64 0, ptr %args)
            """; others) do of, _, pointers, named
        @test of("a_element") == of("b_element") == of("element") == [A, B]
        # (the second array of what each call hands over)
        @test of("c") == [B, C]
    end
end

@testset "what instructions do to memory" begin
    traced("""
            %b_pointer = inttoptr i64 %b to ptr
            store float 1.0, ptr %b_pointer
            call void @llvm.memcpy.p0.p0.i64(ptr %b_pointer, ptr %a, i64 16, i1 false)
            %old = atomicrmw add ptr %a, i32 1 monotonic
            call void @llvm.nvvm.barrier0()
            call void @unknown(ptr %a)
            """) do of, touched, pointers, named
        @test touched() == [[(from(B), false, true)], [(from(B), false, true), (from(A), true, false)], [], "a call to unknown"]
        @test memory_accesses(named["old"])[1][2:3] == (true, true)
    end
end

@testset "assembly" begin
    accesses(text, constraints; result="void", name="") = traced("""
            $(isempty(name) ? "" : "%$name =") call $result asm sideeffect "$text", "$constraints"(i64 %b, i64 %n)
            """) do of, touched, pointers, named
        found = isempty(name) ? only(touched()) : memory_accesses(named[name])
        found isa String || isempty(name) ? found : [(pointers_of(pointers, address), reads, writes) for (address, reads, writes) in found]
    end
    @test accesses("st.global.L2::cache_hint.f32 [\$0], 1.0, \$1;", "l,l") == [(from(B), false, true)]
    @test accesses("ld.global.nc.L2::cache_hint.b32 \$0, [\$1], \$2;", "=r,l,l"; result="i32", name="x") == [(from(B), true, false)]
    @test accesses("red.global.or.b32 [\$0], \$1;", "l,l") == accesses("atom.relaxed.gpu.global.add.u32 %r1, [\$0], 1;", "l,l") == [(from(B), true, true)]
    @test accesses("st.shared.b32 [\$0], 1;", "l,l") == []
    @test accesses("// a note about st.global.b32 [x]\\0Anop_that_nobody_knows;", "l,l") == "assembly with nop_that_nobody_knows"
    @test accesses("mov.b64 \$0, \$1;", "=l,l,l"; result="i64", name="x") == []
    @test accesses("exit;", "l,l") == []
    # whatever isn't known may reach any memory
    for text in ("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [\$0], [\$1, {0, 0, 0}], [\$0];",
                 "discard.global.L2 [\$0], 128;", "prefetch.global.L2 [\$0];", "st.f32 [\$0], 1.0;",
                 "mov.b64 %rd1, \$0; st.global.f32 [%rd1], 1.0;", "call (r), f, (\$0);")
        @test accesses(text, "l,l") isa String
    end
end
