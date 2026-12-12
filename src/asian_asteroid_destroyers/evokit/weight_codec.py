_WEIGHT_SEPARATOR = "__"

_SPECIAL_ENCODE_MAP = {
    "inf": "inf",
    "-inf": "ninf",
    "nan": "nan",
    "-nan": "nnan",
}

_SPECIAL_DECODE_MAP = {
    "inf": "inf",
    "ninf": "-inf",
    "nan": "nan",
    "nnan": "-nan",
}


def _encode_hex_weight(weight: float) -> str:
    if type(weight) is not float:
        raise TypeError(f"Expected native float, got {type(weight).__name__}")
    hex_str = weight.hex()
    if hex_str in _SPECIAL_ENCODE_MAP:
        return _SPECIAL_ENCODE_MAP[hex_str]

    sign_prefix = ""
    if hex_str.startswith("-"):
        sign_prefix = "n"
        hex_str = hex_str[1:]

    mantissa, exponent = hex_str.split("p", maxsplit=1)
    if mantissa.startswith("0x"):
        mantissa = mantissa[2:]
    mantissa_clean = mantissa.replace(".", "z")

    exponent_sign = "p"
    exponent_digits = exponent
    if exponent.startswith("-"):
        exponent_sign = "m"
        exponent_digits = exponent[1:]
    elif exponent.startswith("+"):
        exponent_sign = "p"
        exponent_digits = exponent[1:]

    return f"{sign_prefix}{mantissa_clean}x{exponent_sign}{exponent_digits}"


def _decode_hex_weight(encoded: str) -> float:
    if not encoded:
        raise ValueError("Encoded weight token cannot be empty")

    if encoded in _SPECIAL_DECODE_MAP:
        return float.fromhex(_SPECIAL_DECODE_MAP[encoded])

    current = encoded
    sign = "-" if current.startswith("n") else ""
    if sign:
        current = current[1:]

    mantissa_clean, exponent_encoded = current.split("x", maxsplit=1)
    mantissa = f"0x{mantissa_clean.replace('z', '.')}"

    if exponent_encoded.startswith("m"):
        exponent_sign = "-"
        exponent_digits = exponent_encoded[1:]
    elif exponent_encoded.startswith("p"):
        exponent_sign = "+"
        exponent_digits = exponent_encoded[1:]
    else:
        raise ValueError(
            f"Invalid exponent encoding in weight token: {encoded!r}"
        )

    if not exponent_digits.isdigit():
        raise ValueError(
            f"Invalid exponent digits in weight token: {encoded!r}"
        )

    reconstructed_hex = f"{sign}{mantissa}p{exponent_sign}{exponent_digits}"
    return float.fromhex(reconstructed_hex)


def get_clean_weight_string(weights: tuple[float, ...]) -> str:
    if not weights:
        return ""
    return _WEIGHT_SEPARATOR.join(
        _encode_hex_weight(weight) for weight in weights
    )


def reconstruct_weights(name: str, prefix: str = "") -> tuple[float, ...]:
    raw = name.removeprefix(prefix) if prefix else name
    if raw == "":
        return ()
    tokens = raw.split(_WEIGHT_SEPARATOR)
    if any(token == "" for token in tokens):
        raise ValueError(f"Malformed weight sequence in name: {name!r}")
    return tuple(_decode_hex_weight(token) for token in tokens)
