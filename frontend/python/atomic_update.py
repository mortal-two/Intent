"""A pure i32 replacement expression applied to the value observed by CAS."""

import ast

from .ordered import Ordered, Value


class AtomicExpression(Ordered):
    def __init__(self, fn, region_id):
        super().__init__(fn)
        self.prefix = f"%atomic.{region_id}"

    def fresh(self):
        self.seq += 1
        return f"{self.prefix}.{self.seq}"

    def expr(self, node):
        if isinstance(node, ast.IfExp):
            pred, yes, no = map(self.expr, (node.test, node.body, node.orelse))
            if pred.type != "i1" or yes.type != no.type:
                raise ValueError("atomic update conditional needs a boolean and matching values")
            return self.emit(
                f"arith.select {pred.name}, {yes.name}, {no.name} : {yes.type}", yes.type
            )
        if isinstance(node, ast.Call):
            if (
                ast.unparse(node.func) == self.ns + ".cast"
                and len(node.args) == 2 and not node.keywords
                and ast.unparse(node.args[1]) == self.ns + ".i32"
            ):
                value = ast.literal_eval(node.args[0])
                if type(value) is int and -(1 << 31) <= value < (1 << 31):
                    return self.literal(value, "i32")
            raise ValueError("atomic update constants must use I.cast(literal, I.i32)")
        if (
            isinstance(node, ast.Name) and node.id in self.env
            or isinstance(node, ast.Constant) and type(node.value) is bool
            or isinstance(node, ast.Compare)
            or isinstance(node, ast.BinOp)
            and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor))
        ):
            return super().expr(node)
        raise ValueError("atomic update requires a pure i32 expression over the old value")


def update_region(fn, update, region_id):
    if (
        not isinstance(update, ast.Lambda) or len(update.args.args) != 1
        or update.args.posonlyargs or update.args.kwonlyargs or update.args.defaults
        or update.args.vararg or update.args.kwarg
    ):
        raise ValueError("atomic update requires a lambda with one old-value argument")
    body = AtomicExpression(fn, region_id)
    old = Value(body.prefix + ".old", "i32")
    body.env = {update.args.args[0].arg: old}
    result = body.expr(update.body)
    if result.type != "i32":
        raise ValueError("atomic update replacement must be i32")
    return f'\n^bb0({old.name}: i32):\n' + '\n'.join([
        *body.lines, f'"kir.atomic_update_yield"({result.name}) : (i32) -> ()', ''
    ])
