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

@testset "pointers" begin
    traced("""
            %i = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
            %index = zext i32 %i to i64
            %element = getelementptr float, ptr %a, i64 %index
            %b_pointer = inttoptr i64 %b to ptr
            %b_element = getelementptr float, ptr %b_pointer, i64 %n
            %b_address = ptrtoint ptr %b_element to i64
            %array = addrspacecast ptr %a to ptr addrspace(1)
            %count = atomicrmw add ptr addrspace(1) %array, i64 1 monotonic
            %number = load i64, ptr addrspace(1) %array
            %from_anywhere = load i64, ptr %a
            %by_count = getelementptr float, ptr %a, i64 %count
            %by_number = getelementptr float, ptr %a, i64 %number
            %by_anything = getelementptr float, ptr %a, i64 %from_anywhere
            """) do of, _, pointers, named
        # (what an array holds is data. Through a pointer of no certain space it may also be from the stack or the arguments)
        @test of("by_anything") == :unknown
        @test of("a") == of("a_int") == of("array") == of("element") == of("by_count") == of("by_number") == [A]
        @test of("b") == of("b_pointer") == of("b_element") == of("b_address") == [B]
        @test pointer_origin(pointers, named["b_element"]) == (1, B)
        # a number, also one that was loaded, is no array
        @test of("n") == of("index") == of("count") == of("number") == :unknown
        @test pointer_origin(pointers, named["n"]) === nothing
    end
end

@testset "whoever calculates with an address" begin
    traced("""
            %sum = add i64 %b, %n
            %aligned = and i64 %b, -128
            %distance = sub i64 %b, %a_int
            %there = add i64 %a_int, %distance
            %there_pointer = inttoptr i64 %there to ptr
            %by_index = getelementptr i8, ptr %a, i64 %distance
            %cells = ashr i64 %distance, 2
            %cell = add i64 %cells, %n
            %by_cells = getelementptr float, ptr %a, i64 %cell
            %less = icmp ult i64 %a_int, %b
            %zero_or_one = zext i1 %less to i64
            %compared = getelementptr float, ptr %a, i64 %zero_or_one
            %float = bitcast i64 %b to double
            %back = bitcast double %float to i64
            """) do of, _, pointers, named
        for name in ("sum", "aligned", "distance", "there", "there_pointer", "by_index", "by_cells", "float", "back")
            @test of(name) == :unknown
        end
        @test of("compared") == [A]
    end
end

@testset "several arrays" begin
    traced("""
            %odd = trunc i64 %n to i1
            %b_pointer = inttoptr i64 %b to ptr
            %one_of_two = select i1 %odd, ptr %a, ptr %b_pointer
            %a_or_null = select i1 %odd, ptr %a, ptr null
            %from_null = getelementptr i8, ptr null, i64 %n
            %a_or_from_null = select i1 %odd, ptr %a, ptr %from_null
            %further_or_null = getelementptr i8, ptr %a_or_null, i64 %n
            %a_or_undef = select i1 %odd, ptr %a, ptr undef
            %a_or_constant = select i1 %odd, i64 %a_int, i64 140001234567168
            %n_pointer = inttoptr i64 %n to ptr
            %a_or_number = select i1 %odd, ptr %a, ptr %n_pointer
            %loaded = load ptr, ptr %a
            %a_or_loaded = select i1 %odd, ptr %a, ptr %loaded
            br label %loop
        loop:
            %p = phi ptr [ %a, %entry ], [ %q, %loop ]
            %q = phi ptr [ %b_pointer, %entry ], [ %p, %loop ]
            %up = phi ptr [ %a, %entry ], [ %further, %loop ]
            %k = phi i64 [ 0, %entry ], [ %next, %loop ]
            %next = add i64 %k, 1
            %further = getelementptr float, ptr %up, i64 %n
            %q_element = getelementptr float, ptr %q, i64 %k
            %lost = phi ptr [ %a, %entry ], [ %n_pointer, %loop ]
            %again = icmp slt i64 %next, %n
            br i1 %again, label %loop, label %done
        done:
            """) do of, _, pointers, named
        @test of("one_of_two") == of("p") == of("q") == of("q_element") == [A, B]
        @test of("up") == of("further") == [A]
        # (null is no array, but `undef` may be any, and what is made from null, too)
        @test of("a_or_null") == [A] && of("a_or_undef") == :unknown
        @test of("from_null") == of("a_or_from_null") == of("further_or_null") == :unknown
        @test of("a_or_constant") == of("a_or_number") == of("a_or_loaded") == of("loaded") == of("lost") == :unknown
        @test pointer_origin(pointers, named["q"]) === nothing
    end
end

@testset "parts of the arguments" begin
    traced("""
            %any_place = getelementptr ptr, ptr %args, i64 %n
            %any = load ptr, ptr %any_place
            %half = load i32, ptr %args_b
            %two = load <2 x i64>, ptr %args_b
            %second = extractelement <2 x i64> %two, i32 1
            %struct = load { i64, { ptr, i64 } }, ptr %args_b
            %c = extractvalue { i64, { ptr, i64 } } %struct, 1, 0
            %n_again = extractvalue { i64, { ptr, i64 } } %struct, 1, 1
            %size = load i64, ptr %any_place
            %by_size = getelementptr float, ptr %a, i64 %size
            %by_n = getelementptr float, ptr %a, i64 %n_again
            """) do of, _, pointers, named
        @test of("any") == of("half") == of("second") == of("n_again") == :unknown
        @test of("c") == [C]
        # (an index from anywhere in the arguments may be an address, but one from a certain field isn't)
        @test of("by_size") == :unknown && of("by_n") == [A]
    end
end

@testset "structs that the kernel puts together" begin
    traced("""
            %b_pointer = inttoptr i64 %b to ptr
            %one = insertvalue { float, { ptr, i64 } } zeroinitializer, ptr %a, 1, 0
            %both = insertvalue { float, { ptr, i64 } } %one, i64 %b, 1, 1
            %first = extractvalue { float, { ptr, i64 } } %both, 1, 0
            %second = extractvalue { float, { ptr, i64 } } %both, 1, 1
            %inner = extractvalue { float, { ptr, i64 } } %both, 1
            %of_inner = extractvalue { ptr, i64 } %inner, 0
            %packed = insertvalue { float, { ptr, i64 } } zeroinitializer, { ptr, i64 } %inner, 1
            %unpacked = extractvalue { float, { ptr, i64 } } %packed, 1, 1
            %odd = trunc i64 %n to i1
            %other = insertvalue { float, { ptr, i64 } } zeroinitializer, ptr %b_pointer, 1, 0
            %choice = select i1 %odd, { float, { ptr, i64 } } %both, { float, { ptr, i64 } } %other
            %chosen = extractvalue { float, { ptr, i64 } } %choice, 1, 0
            %chosen_number = extractvalue { float, { ptr, i64 } } %choice, 1, 1
            %with_n = insertvalue { float, { ptr, i64 } } %both, i64 %n, 1, 1
            %n_in_it = extractvalue { float, { ptr, i64 } } %with_n, 1, 1
            %beside_n = extractvalue { float, { ptr, i64 } } %with_n, 1, 0
            """) do of, _, pointers, named
        @test of("first") == of("of_inner") == of("beside_n") == [A]
        @test of("second") == of("unpacked") == [B]
        @test of("chosen") == [A, B] && of("chosen_number") == [B]
        @test of("n_in_it") == :unknown
    end
end

@testset "the stack" begin
    traced("""
            %b_pointer = inttoptr i64 %b to ptr
            %variable = alloca [2 x ptr]
            %place = getelementptr [2 x ptr], ptr %variable, i64 0, i64 1
            store ptr %a, ptr %variable
            store ptr %b_pointer, ptr %place
            store ptr %a, ptr %place
            %first = load ptr, ptr %variable
            %second = load ptr, ptr %place
            %running = alloca [2 x ptr]
            %somewhere = getelementptr [2 x ptr], ptr %running, i64 0, i64 %n
            store ptr %a, ptr %running
            store ptr %b_pointer, ptr %somewhere
            %from_running = load ptr, ptr %running
            %half = alloca ptr
            store ptr %a, ptr %half
            store i32 0, ptr %half
            %from_half = load ptr, ptr %half
            %copy = alloca [2 x ptr]
            call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %args, i64 16, i1 false)
            %from_copy = load ptr, ptr %copy
            %given = alloca ptr
            store ptr %a, ptr %given
            call void @unknown(ptr %given)
            %from_given = load ptr, ptr %given
            %kept = alloca ptr
            store ptr %a, ptr %kept
            store ptr %kept, ptr %a
            %from_kept = load ptr, ptr %kept
            """) do of, _, pointers, named
        @test of("first") == [A] && of("second") == [A, B]
        @test of("from_running") == of("from_half") == of("from_copy") == of("from_given") == of("from_kept") == :unknown
        @test pointers_of(pointers, named["place"]) == GPUCompiler.OWN_MEMORY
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
    # called from two places, with other arrays, another place in the arguments, and an index that is an address
    traced("""
            %b_pointer = inttoptr i64 %b to ptr
            %a_element = call ptr @element(ptr %a, i64 %n, ptr %args_b)
            %b_element = call ptr @element(ptr %b_pointer, i64 0, ptr %args)
            """; others) do of, _, pointers, named
        @test of("a_element") == of("b_element") == of("element") == [A, B]
        @test of("c") == :unknown
    end
    traced("""
            %a_element = call ptr @element(ptr %a, i64 %b, ptr %args_b)
            """; others) do of, _, pointers, named
        @test of("element") == of("a_element") == :unknown
    end
end

@testset "functions that others may call" begin
    others = """
        define internal ptr @element(ptr %array, i64 %index) {
            %element = getelementptr float, ptr %array, i64 %index
            ret ptr %element
        }"""
    # its address is in memory, or it is called with other types
    for more in ("store ptr @element, ptr %a", "%x = call ptr @element(ptr %a, i32 0)", "%x = call ptr @element(ptr %a)")
        traced("""
            %a_element = call ptr @element(ptr %a, i64 %n)
            $more
            """; others) do of, _, pointers, named
            @test of("element") == of("a_element") == :unknown
        end
    end
end

@testset "arguments that the kernel changes" begin
    for change in ("store ptr %a, ptr %args_n", "%place = getelementptr ptr, ptr %args, i64 %n\nstore ptr %a, ptr %place", "call void @unknown(ptr %args)",
                   "store ptr %args, ptr %a", "call void @llvm.memcpy.p0.p0.i64(ptr %args, ptr %a, i64 8, i1 false)")
        traced(change) do of, _, pointers, named
            @test of("a") == :unknown
        end
    end
    traced("""
            %copy = alloca [4 x ptr]
            call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %args, i64 32, i1 false)
            """) do of, _, pointers, named
        @test of("a") == [A]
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
    # a division behind a branch, with a place to jump to, and a store behind one
    @test accesses("@!\$0 bra \$\$L_beside_\${:uid};\\0Adiv.rn.f32 \$1, \$1, \$1;\\0A\$\$L_beside_\${:uid}:", "l,l") == []
    @test accesses("bra \$\$L_\${:uid}; \$\$L_\${:uid}: st.global.b32 [\$0], 1;", "l,l") == [(from(B), false, true)]
    # a branch makes nothing else harmless: all of the text is read
    for beside in ("st.global.f32 [%rd1], 1.0;", "ld.f32 %f1, [\$0];", "call (r), f, (\$0);", "atom.add.u32 %r1, [\$0], 1;", "ld.param.u64 %rd1, [kernel_param_0];")
        text = "@!\$1 bra \$\$L_\${:uid};\\0Adiv.rn.f32 %f2, %f2, %f2;\\0A$beside\\0A\$\$L_\${:uid}:"
        @test accesses(text, "l,l") isa String || startswith(beside, "ld.param")
        @test accesses(replace(text, "bra" => "brx.idx"), "l,l") isa String
    end
    # (what a kernel loads from its parameters is no array, but the result of such assembly isn't a number either)
    traced("""
            %x = call i64 asm "bra \$\$L_\${:uid}; \$\$L_\${:uid}: ld.param.u64 \$0, [kernel_param_0];", "=l"()
            %by_x = getelementptr i8, ptr %a, i64 %x
            """) do of, _, pointers, named
        @test of("by_x") == :unknown
    end
    # One of several results of a calculation is a number, if nothing went into it that has to do with an address
    traced("""
            %f = sitofp i64 %n to float
            %q = call { float, float } asm "@!\$4 bra \$\$L_\${:uid};\\0Adiv.rn.f32 \$0, \$2, \$3;\\0Adiv.rn.f32 \$1, \$3, \$2;\\0A\$\$L_\${:uid}:", "=f,=f,f,f,b"(float %f, float 3.0, i1 false)
            %q1 = extractvalue { float, float } %q, 1
            %i = fptosi float %q1 to i64
            %by_quotient = getelementptr i8, ptr %a, i64 %i
            %number = add i64 %b, 0
            %two = call { i64, i64 } asm "add.s64 \$0, \$2, 1; mov.b64 \$1, \$2;", "=l,=l,l"(i64 %number)
            %t1 = extractvalue { i64, i64 } %two, 1
            %by_address = getelementptr i8, ptr %a, i64 %t1
            %loaded = call { i64, i64 } asm "ld.v2.u64 {\$0, \$1}, [\$2];", "=l,=l,l"(i64 5)
            %l1 = extractvalue { i64, i64 } %loaded, 1
            %by_loaded = getelementptr i8, ptr %a, i64 %l1
            %pointers = call { ptr, i64 } asm "mov.b64 \$0, \$2; mov.b64 \$1, \$2;", "=l,=l,l"(i64 5)
            %p1 = extractvalue { ptr, i64 } %pointers, 1
            %by_pointers = getelementptr i8, ptr %a, i64 %p1
            """) do of, _, pointers, named
        @test of("by_quotient") == [A]
        @test of("by_address") == of("by_loaded") == of("by_pointers") == :unknown
    end
    # What assembly loads from an array is data, like with any other load. An entry of a table can say where to look in the next one
    for (text, known) in ("ld.global.nc.L2::cache_hint.v2.b64 {\$0, \$1}, [\$2], \$3;" => true, "ld.global.v2.u64 {\$0, \$1}, [\$2];" => true,
                          "ld.global.u64 \$0, [\$2]; mov.b64 \$1, \$2;" => false, "ld.global.u64 \$0, [\$2]; ld.shared.u64 \$1, [\$3];" => false,
                          "ld.v2.u64 {\$0, \$1}, [\$2];" => false, "ld.shared.v2.u64 {\$0, \$1}, [\$2];" => false, "ld.param.v2.b64 {\$0, \$1}, [kernel_param_0];" => false)
        traced("""
                %row = call { i64, i64 } asm "$text", "=l,=l,l,l"(ptr %a, i64 1)
                %e1 = extractvalue { i64, i64 } %row, 1
                %f = sitofp i64 %e1 to float
                %g = fmul float %f, 3.0
                %i = fptosi float %g to i64
                %by_entry = getelementptr i8, ptr %a, i64 %i
                """) do of, _, pointers, named
            @test of("by_entry") == (known ? [A] : :unknown)
        end
    end
    # (a result that begins as the address stays it, if the load doesn't happen)
    traced("""
            %b_address = add i64 %b, 0
            %maybe = call i64 asm "@\$2 ld.global.u64 \$0, [\$1];", "=l,l,b,0"(i64 %b_address, i1 false, i64 %b_address)
            %by_maybe = getelementptr i8, ptr %a, i64 %maybe
            %really = call i64 asm "@\$2 ld.global.u64 \$0, [\$1];", "=l,l,b"(i64 %b_address, i1 false)
            %by_really = getelementptr i8, ptr %a, i64 %really
            """) do of, _, pointers, named
        @test of("by_maybe") == :unknown && of("by_really") == [A]
    end
    # A vector of constants holds no address, unless one of them is made of one
    for (constant, known) in ("<float 2.0, float 3.0>" => true, "<float 2.0, float 2.0>" => true, "poison" => true, "<float 2.0, float poison>" => true,
                              "<float 2.0, float bitcast (i32 ptrtoint (ptr @other to i32) to float)>" => false)
        traced("""
                %f = sitofp i64 %n to float
                %v0 = insertelement <2 x float> poison, float %f, i32 0
                %v = insertelement <2 x float> %v0, float %f, i32 1
                %w = fmul <2 x float> %v, $constant
                %e = extractelement <2 x float> %w, i32 1
                %i = fptosi float %e to i64
                %by_vector = getelementptr i8, ptr %a, i64 %i
                """; others="@other = external global i32") do of, _, pointers, named
            @test of("by_vector") == (known ? [A] : :unknown)
        end
    end
    # whatever isn't known may reach any memory
    for text in ("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [\$0], [\$1, {0, 0, 0}], [\$0];",
                 "discard.global.L2 [\$0], 128;", "prefetch.global.L2 [\$0];", "st.f32 [\$0], 1.0;",
                 "mov.b64 %rd1, \$0; st.global.f32 [%rd1], 1.0;", "call (r), f, (\$0);")
        @test accesses(text, "l,l") isa String
    end
end
