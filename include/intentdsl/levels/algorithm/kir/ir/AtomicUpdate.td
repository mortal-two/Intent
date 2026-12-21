include "mlir/Interfaces/SideEffectInterfaces.td"

class IndexedAtomicUpdate<Dialect d, string name, dag operands>
    : Op<d, name, [SingleBlock, IsolatedFromAbove]> {
  let arguments = !con(operands, (ins StrAttr:$ordering, UnitAttr:$in_bounds));
  let results = (outs I32Tensor:$previous);
  let regions = (region AnyRegion:$update);
}

class AtomicUpdateYield<Dialect d> : Op<d, "atomic_update_yield", [Terminator, Pure]> {
  let arguments = (ins I32:$desired);
}
