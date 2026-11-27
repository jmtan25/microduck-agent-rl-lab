"""Small strict validator for the limited schemas used by application tools."""

import math


def validate(value, schema, path="input"):
    kind = schema.get("type")
    types = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }
    if (
        kind not in types
        or not isinstance(value, types[kind])
        or (kind in ("integer", "number") and isinstance(value, bool))
    ):
        raise ValueError(path + ": expected " + str(kind))
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(path + ": unsupported value")
    if kind == "object":
        props = schema.get("properties", {})
        if set(value) - set(props):
            raise ValueError(path + ": unexpected fields")
        if set(schema.get("required", [])) - set(value):
            raise ValueError(path + ": missing required fields")
        for k, v in value.items():
            validate(v, props[k], path + "." + k)
    elif kind == "array":
        if len(value) > schema.get("maxItems", 100):
            raise ValueError(path + ": too many items")
        for v in value:
            validate(v, schema["items"], path + "[]")
    elif kind == "string":
        if (
            not schema.get("minLength", 0)
            <= len(value)
            <= schema.get("maxLength", 10000)
        ):
            raise ValueError(path + ": invalid length")
        if "\x00" in value:
            raise ValueError(path + ": NUL not allowed")
    elif kind in ("integer", "number"):
        if not math.isfinite(value) or not schema.get(
            "minimum", -1e100
        ) <= value <= schema.get("maximum", 1e100):
            raise ValueError(path + ": outside bounds")
    return value


def obj(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def string(maximum=2000):
    return {"type": "string", "minLength": 1, "maxLength": maximum}


TASK = {"type": "integer", "minimum": 1, "maximum": 8}
