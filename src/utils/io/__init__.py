from pydoc import locate
from typing import Any, Union

literals = {
    'n_experts': 'int',
    'embedding': 'str',
    'degree': 'int',
    'n_components': 'int',
    'feature_degree': 'int'
}


def cast_value(k: str, v: Any):
    def type_cast(value: Any, type_literal: str):
        caster = locate(type_literal)
        return caster(value)

    if k in literals:
        return type_cast(v, literals[k])
    else:
        return v


def get_readable_name(var: Union[str, None], prefix: str):
    if var is not None:
        tmp_name = ''
        if var != prefix:
            tmp_name = var.replace(f'{prefix}.', '').strip()
        if not tmp_name:
            tmp_name = var.replace('.', '')
    else:
        tmp_name = 'x'
    return tmp_name
