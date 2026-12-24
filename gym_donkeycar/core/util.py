import re


def replace_float_notation(string: str) -> str:
    """
    Replace unity float notation for languages like
    French or German that use comma instead of dot.
    This convert the json sent by Unity to a valid one.
    Ex: "test": 1,2, "key": 2 -> "test": 1.2, "key": 2

    :param string: The incorrect json string
    :return: Valid JSON string
    """
    # Match only object values that contain a comma decimal separator (plus
    # optional scientific exponent) so valid integers, strings, and arrays stay
    # untouched. Allow whitespace before the ',' or '}' delimiter and arbitrary
    # key names (digits, hyphens).
    regex_french_notation = r'("(?:[^"\\]|\\.)*"\s*:\s*)(?P<num>-?\d+,\d+(?:[eE][+-]?\d+)?)(?=\s*[,}])'

    def replace_match(match):
        return match.group(1) + match.group("num").replace(",", ".")

    return re.sub(regex_french_notation, replace_match, string)
