#include "../Resident.h"
namespace CI_UNIT_NAMESPACE {
void registerAtomics(compilerinfra::Unit &unit) {
  registerResident(unit,"keyed-atomics",[](mlir::Operation *op){
    return contains(op,{"atomic_add","atomic_exchange","atomic_cas","atomic_rmw","atomic_update","fill_ranges"});
  });
}
}
