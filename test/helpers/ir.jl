# apply `f` to the function `f` of a module, returning its result and the new, valid IR
function transform_function(f, ir)
    Context() do _
        mod = parse(LLVM.Module, ir)
        result = f(mod.functions["f"])
        verify(mod)
        result, string(mod)
    end
end
occurrences(needle, haystack) = length(collect(eachmatch(needle isa Regex ? needle : Regex("\\Q$needle\\E"), haystack)))
