"""Small formatting helpers shared by runtime reporting."""


def rate(tokens, milliseconds):
    return tokens * 1000 / milliseconds if milliseconds > 0 else None


def number(value, suffix="", digits=2):
    return "—" if value is None else f"{value:,.{digits}f}{suffix}"


def mib(value):
    return number(value / 1048576, " MiB")
