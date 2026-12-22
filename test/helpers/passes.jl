module IRPasses

using ..LLVM, ..LLVM.IR, ..LLVM.Passes

# run a function pass on textual IR (with opaque pointers), and return whether it changed
# anything, and the result
function transform(pass!, ir::String)
    Context(; opaque_pointers=true) do ctx
        @dispose mod=parse(LLVM.Module, ir) pb=PassBuilder() begin
            verify(mod)
            changed = false
            pass = FunctionPass("test", (f, am) -> (changed |= pass!(f, am)); analyses=true)
            register!(pb, pass)
            add!(pb, FunctionPassManager()) do fpm
                add!(fpm, pass)
            end
            run!(pb, mod)
            verify(mod)
            (changed, string(mod))
        end
    end
end

# `n` instructions in a row
padding(n; name="pad", start="%x") =
    join(("%$name$i = fadd float $(i == 1 ? start : "%$name$(i-1)"), 1.0" for i in 1:n), '\n')

end
