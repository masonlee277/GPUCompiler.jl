# Products that are fused into sums
#
# `ptxas` fuses a product into the sums that use it, which then round only once, if all its uses are
# sums in the same block. So a pass that splits a block between them would change the results.

is_fp_sum(inst::LLVM.Instruction) = inst isa LLVM.FAddInst || inst isa LLVM.FSubInst

# the sums that use a value or its negative
function sums_of(inst::LLVM.Instruction)
    sums = LLVM.Instruction[]
    for user in inst.users
        is_fp_sum(user) && push!(sums, user)
        user isa LLVM.FNegInst && append!(sums, sums_of(user))
    end
    return sums
end

used_by_sums_only(inst::LLVM.Instruction) = all(inst.users) do user
    LLVM.parent(user) == LLVM.parent(inst) &&
        (is_fp_sum(user) || user isa LLVM.FNegInst && used_by_sums_only(user))
end

"""
    repeat_fused_products!(inst::LLVM.Instruction)

Repeat each product that comes before `inst`, and is fused into a sum behind it, right before that
sum. Then the block can be split at `inst`. Fused products cost nothing, so this doesn't either.
"""
function repeat_fused_products!(inst::LLVM.Instruction)
    insts = collect(LLVM.parent(inst).instructions)
    split = findfirst(==(inst), insts)
    # with their negatives
    products = LLVM.Instruction[]
    for x in insts[1:split-1]
        if x isa LLVM.FMulInst && used_by_sums_only(x) || x isa LLVM.FNegInst && x.operands[1] in products
            push!(products, x)
        end
    end
    function repeat_operands!(user)
        for (i, x) in enumerate(user.operands)
            x in products || continue
            user.operands[i] = new = move!(copy(x), LLVM.before(user))
            repeat_operands!(new)
        end
    end
    for user in insts[split:end]
        (is_fp_sum(user) || user isa LLVM.FNegInst) && repeat_operands!(user)
    end
    foreach(x -> isempty(x.uses) && erase!(x), reverse(products))
    return
end
