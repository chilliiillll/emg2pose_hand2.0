"""Keep the original 400-sample target grid while requiring real context."""


def first_frame(history):
    return max(0, (history - 400 + 19) // 20)


def signal_slice(start, skip, history, frames):
    end = start + 400 + 20 * skip
    if frames < 1 or end - history < start:
        raise ValueError("insufficient real history")
    return slice(end - history, end + 20 * (frames - 1))
