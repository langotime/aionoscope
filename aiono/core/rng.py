from __future__ import annotations

import hashlib
import time

import torch

_MAX_SEED = 2**63 - 1


def _validate_non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return value


def rng_derive_seed(*parts: int) -> int:
    """Derive a deterministic positive 63-bit seed from integer coordinates.

    Uses Blake2b over length-delimited ASCII encodings so results are independent
    of Python hash randomization, CPU/GPU placement, and incur zero device syncs.
    """
    if not parts:
        raise ValueError("rng_derive_seed requires at least one integer part.")
    hasher = hashlib.blake2b(digest_size=8)
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, int):
            raise TypeError(
                f"rng_derive_seed parts must be ints, got {type(part).__name__}."
            )
        encoded = str(part).encode("ascii")
        hasher.update(f"{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
    raw = int.from_bytes(hasher.digest(), byteorder="big", signed=False)
    return 1 + (raw % (_MAX_SEED - 1))


def rng_is_initial_state(rng: torch.Generator) -> bool:
    """Return True when a generator still matches its freshly seeded initial state."""
    fresh = torch.Generator(device=rng.device)
    fresh.manual_seed(int(rng.initial_seed()))
    return bool(torch.equal(rng.get_state(), fresh.get_state()))


def rng_make_generator(
    rng: torch.Generator | None,
    device: torch.device,
) -> tuple[torch.Generator, int, bool]:
    """Return a generator on the requested device and its seed.

    Returns (generator, seed, created).
    """

    if rng is None:
        seed = int(time.time_ns() % _MAX_SEED)
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator, seed, True

    if rng.device.type != device.type:
        raise ValueError(
            "Provided torch.Generator device type does not match requested device type. "
            f"rng.device={rng.device}, requested={device}."
        )

    if rng.device.index is not None and device.index is not None and rng.device.index != device.index:
        raise ValueError(
            "Provided torch.Generator device index does not match requested device index. "
            f"rng.device={rng.device}, requested={device}."
        )

    return rng, int(rng.initial_seed()), False


def rng_split(
    rng: torch.Generator,
    num_children: int,
    device: torch.device,
) -> list[torch.Generator]:
    """Split a generator into independent child generators (v1 RNG sequence).

    Note: On CUDA, ``seeds.tolist()`` performs a single batched device-to-host
    sync per split call to preserve the exact v1 ``torch.randint`` sequence. For
    sync-free top-level seed splitting, prefer ``rng_split_from_seed`` (note that
    downstream ``Seq``, ``ViewChain``, ``PackedMixtureNode``, and
    ``ChannelContract`` validation may still perform device syncs).
    """

    if num_children <= 0:
        raise ValueError(f"num_children must be positive, got {num_children}.")

    seeds = torch.randint(
        low=0,
        high=_MAX_SEED,
        size=(num_children,),
        generator=rng,
        device=device,
        dtype=torch.int64,
    )  # [num_children]

    child_generators: list[torch.Generator] = []
    for seed in seeds.tolist():
        child = torch.Generator(device=device)
        child.manual_seed(int(seed))
        child_generators.append(child)

    return child_generators


def rng_split_from_seed(
    seed: int,
    num_children: int,
    device: torch.device,
) -> list[torch.Generator]:
    """Create independent child generators via counter-based seed derivation.

    Performs zero GPU random draws and zero host-device synchronizations.
    """
    _validate_non_negative_int(seed, name="seed")
    if num_children <= 0:
        raise ValueError(f"num_children must be positive, got {num_children}.")

    child_generators: list[torch.Generator] = []
    for child_idx in range(num_children):
        child = torch.Generator(device=device)
        child.manual_seed(rng_derive_seed(seed, child_idx))
        child_generators.append(child)
    return child_generators
