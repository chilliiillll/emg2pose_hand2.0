def edit_drive(drives, channel, mode, value=None, *, start=0, steps=None):
    """Edit a copy of [..., time, drive]. Keep the input to undo."""
    end = drives.size(-2) if steps is None else start + steps
    if not 0 <= channel < drives.size(-1) or not 0 <= start < end <= drives.size(-2):
        raise ValueError("Invalid drive channel or interval")
    result = drives.clone()
    x = drives[..., start:end, channel]
    if mode == "gain":
        y = x * value
    elif mode == "freeze":
        y = x[..., :1]
    elif mode == "suppress":
        y = 0
    elif mode == "replace":
        y = value
    else:
        raise ValueError(mode)
    result[..., start:end, channel] = y
    return result
