"""Griffe extension that documents method aliases such as `Expr.eq = Expr.__eq__`.

Griffe reads the source statically, so `eq = __eq__` would otherwise be documented as
a class attribute with no docstring. This replaces each such attribute with a copy of
the method it points to, under the alias name.
"""

from __future__ import annotations

from typing import Any

import griffe


class MethodAliases(griffe.Extension):
    def on_class_members(self, *, cls: griffe.Class, **kwargs: Any) -> None:
        for name, member in list(cls.members.items()):
            if (
                name.startswith("_")
                or member.is_alias
                or not member.is_attribute
                or member.value is None
            ):
                continue
            target = cls.members.get(str(member.value))
            if target is None or target.is_alias or not target.is_function:
                continue
            alias = griffe.Function(
                name,
                lineno=member.lineno,
                endlineno=member.endlineno,
                parameters=target.parameters,
                returns=target.returns,
                decorators=target.decorators,
                docstring=target.docstring,
                parent=cls,
            )
            alias.labels = set(target.labels)
            cls.set_member(name, alias)
