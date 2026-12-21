#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::kir {
inline mlir::LogicalResult verifyAtomicUpdate(mlir::Operation *op) {
  using namespace mlir;
  auto &region = op->getRegion(0);
  if (!llvm::hasSingleElement(region) || region.front().empty() ||
      region.front().getNumArguments() != 1 ||
      !region.front().getArgument(0).getType().isInteger(32) ||
      region.front().back().getName().stripDialect() != "atomic_update_yield" ||
      region.front().back().getName().getDialectNamespace() !=
          op->getName().getDialectNamespace())
    return op->emitError("atomic update requires one old i32 argument and an i32 yield");
  auto validType = [](Type t) { return t.isInteger(32) || t.isInteger(1); };
  for (Operation &inner : region.front().without_terminator()) {
    if (!isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
             arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::CmpIOp,
             arith::SelectOp>(inner) ||
        !llvm::all_of(inner.getOperandTypes(), validType) ||
        !llvm::all_of(inner.getResultTypes(), validType))
      return inner.emitError("atomic replacement must use pure i32 and boolean operations");
  }
  return success();
}
} // namespace intentdsl::kir
