# what passes ask about instructions, and about their operands, which can be any value

intrinsic_name(::Value) = ""
intrinsic_name(inst::LLVM.CallInst) =
    inst.called_operand isa LLVM.Function ? inst.called_operand.name : ""

# instructions that only compute a value from their operands, and can be computed anywhere
const PURE_INTRINSICS = ("llvm.fma.", "llvm.fmuladd.", "llvm.fabs.", "llvm.sqrt.", "llvm.copysign.",
                         "llvm.minnum.", "llvm.maxnum.", "llvm.minimum.", "llvm.maximum.",
                         "llvm.smin.", "llvm.smax.", "llvm.umin.", "llvm.umax.",
                         "llvm.nvvm.rcp.", "llvm.nvvm.fmin.", "llvm.nvvm.fmax.",
                         "llvm.nvvm.sqrt.", "llvm.nvvm.div.", "llvm.nvvm.fabs.")

# (without integer divisions, which could trap where they weren't executed before)
const PureInst = Union{LLVM.TruncInst,LLVM.ZExtInst,LLVM.SExtInst,LLVM.BitCastInst,
                       LLVM.FPTruncInst,LLVM.FPExtInst,LLVM.SIToFPInst,LLVM.UIToFPInst,
                       LLVM.FPToSIInst,LLVM.FPToUIInst,LLVM.FNegInst,LLVM.FAddInst,
                       LLVM.FSubInst,LLVM.FMulInst,LLVM.FDivInst,LLVM.AddInst,LLVM.SubInst,
                       LLVM.MulInst,LLVM.ShlInst,LLVM.LShrInst,LLVM.AShrInst,LLVM.AndInst,
                       LLVM.OrInst,LLVM.XorInst,LLVM.ICmpInst,LLVM.FCmpInst,LLVM.SelectInst,
                       LLVM.ExtractValueInst,LLVM.InsertValueInst,LLVM.ExtractElementInst,
                       LLVM.InsertElementInst,LLVM.GetElementPtrInst}

is_pure(::Value) = false
is_pure(::PureInst) = true
is_pure(inst::LLVM.CallInst) =
    any(prefix -> startswith(intrinsic_name(inst), prefix), PURE_INTRINSICS)

operands_of(inst::LLVM.CallInst) = collect(inst.arguments)
operands_of(inst::LLVM.Instruction) = collect(inst.operands)

# the type of the value that is loaded or stored
access_type(inst::LLVM.LoadInst) = inst.value_type
access_type(inst::LLVM.StoreInst) = inst.operands[1].value_type
