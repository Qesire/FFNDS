"""Fixed panel for the signed suffix tests. No outcome-dependent selection."""

from itertools import product


def plan(mode):
    if mode not in ("repair", "preserve"):
        raise ValueError("unknown intervention")
    all_actions = list(product(range(4), repeat=4))
    singles = [a for a in all_actions if sum(bool(x) for x in a) == 1]
    if mode == "repair":
        train = ("1100", "0022", "3030", "0201", "1320", "0132", "2131", "3212")
        hold = (
            "1010",
            "0303",
            "2001",
            "0120",
            "3100",
            "0032",
            "2301",
            "0113",
            "3032",
            "1210",
            "2210",
            "0321",
            "1111",
            "2222",
            "3333",
            "1323",
        )
    else:
        train = ("1212", "2323", "3131", "1123", "2231", "3312", "1231", "2312")
        hold = (
            "1111",
            "2222",
            "3333",
            "1221",
            "2332",
            "3113",
            "2112",
            "3223",
            "1331",
            "1122",
            "2233",
            "3311",
            "1321",
            "2132",
            "3213",
            "3123",
        )
    actions = [(0, 0, 0, 0), *singles, *(tuple(map(int, x)) for x in train + hold)]
    if len(set(actions)) != 37:
        raise RuntimeError("duplicate pilot or test action")
    return actions, list(range(13, 21)), list(range(21, 37))
